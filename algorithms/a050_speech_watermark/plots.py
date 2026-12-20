import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import load_data, fixed_segments
from model import WMSystem, N_BITS
from train import weights

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def read_log(path):
    with open(path) as fp:
        rows = list(csv.DictReader(fp))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def run_log(r):
    # PQ模型是中途分出来的，前面接上原模型的记录
    d = read_log(os.path.join(r, 'log.csv'))
    name = os.path.basename(r.rstrip('/\\'))
    if 'PQ' in name:
        p = read_log(os.path.join(os.path.dirname(r.rstrip('/\\')), name.split('PQ')[0], 'log.csv'))
        keep = p['epoch'] < d['epoch'][0]
        d = {k: np.concatenate([p[k][keep], d[k]]) for k in d}
    return d


def curves(runs, labels, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for r, lb in zip(runs, labels):
        d = run_log(r)
        ax[0].plot(d['epoch'], d['val_ber'], label=lb)
        ax[1].plot(d['epoch'], d['val_snr'], label=lb)
    ax[0].set_ylabel('验证集 BER (%)'); ax[0].set_yscale('log')
    ax[1].set_ylabel('验证集 SNR (dB)')
    for a in ax:
        a.set_xlabel('epoch'); a.grid(alpha=0.3); a.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def weight_fig(n_ini, n_hop, pq_len, epochs, out):
    k = np.arange(epochs)
    w = np.array([weights(i, n_ini, n_hop, 1.0, pq_len) for i in k])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(k, w[:, 1], label='w_sp')
    ax.plot(k, w[:, 0], label='w_wm')
    ax.plot(k, w[:, 2], ':', label='w_pq')
    ax.set_xlabel('epoch'); ax.set_ylabel('权重'); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


@torch.no_grad()
def spec_example(runs, labels, data_path, out, idx=5):
    x = fixed_segments(load_data(data_path)['test'], per_utt=1)[idx:idx + 1]
    msg = torch.randint(0, 2, (1, N_BITS), generator=torch.Generator().manual_seed(0)).float()
    sigs = [('原始语音', x[0].numpy())]
    for r, lb in zip(runs, labels):
        net = WMSystem()
        net.load_state_dict(torch.load(os.path.join(r, 'best.pt'), map_location='cpu'))
        net.eval()
        y, _, _ = net.embed(x, msg)
        sigs.append((lb + ' 水印残差', (y - x)[0].numpy()))
    fig, ax = plt.subplots(len(sigs), 1, figsize=(8, 2.2 * len(sigs)))
    for a, (t, s) in zip(ax, sigs):
        a.specgram(s + 1e-9, NFFT=512, Fs=16000, noverlap=256, cmap='magma', vmin=-150, vmax=-40)
        a.set_title(t); a.set_ylabel('Hz')
    ax[-1].set_xlabel('时间 (s)')
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def load_results(csv_path):
    with open(csv_path, encoding='utf-8-sig') as fp:
        return [r for r in csv.DictReader(fp) if not r['model'].endswith('raw')]


def pesq_fig(csv_path, out):
    rows = {r['model']: r for r in load_results(csv_path)}
    lv = [l for l in ['A0', 'A10', 'A20', 'A30'] if l in rows]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    x = np.arange(len(lv))
    for j, key in enumerate(['PESQ', 'SNR']):
        a = ax[j]
        a.bar(x - 0.2, [float(rows[l][key]) for l in lv], 0.4, label='MAE')
        a.bar(x + 0.2, [float(rows[l + 'PQ'][key]) if l + 'PQ' in rows else 0 for l in lv], 0.4, label='MAE+PMSQE')
        a.set_xticks(x)
        a.set_xticklabels([l[1:] + '%' for l in lv])
        a.set_xlabel('训练攻击比例')
        a.set_ylabel(key if key == 'PESQ' else 'SNR (dB)')
        a.legend(); a.grid(axis='y', alpha=0.3)
    ax[0].set_ylim(2.5, 4.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def nice_name(m):
    lv = m[1:].split('PQ')[0]
    return '训练%s%%' % lv + ('+PQ' if 'PQ' in m else '')


def ber_fig(csv_path, out):
    rows = load_results(csv_path)
    rows.sort(key=lambda r: (int(r['model'][1:].split('PQ')[0]), 'PQ' in r['model']))
    lv = ['BER@0%', 'BER@10%', 'BER@20%', 'BER@30%']
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.8 / len(rows)
    for i, r in enumerate(rows):
        ax.bar(np.arange(4) + i * w, [float(r[k]) for k in lv], w, label=nice_name(r['model']))
    ax.set_xticks(np.arange(4) + w * (len(rows) - 1) / 2)
    ax.set_xticklabels(['0%', '10%', '20%', '30%'])
    ax.set_xlabel('测试攻击比例'); ax.set_ylabel('BER (%)'); ax.legend(); ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/libri.pkl')
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--labels', nargs='+', required=True)
    ap.add_argument('--results', default='results/results.csv')
    ap.add_argument('--out', default='figs')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    curves(a.runs, a.labels, os.path.join(a.out, '训练曲线.png'))
    weight_fig(25, 3, 30, 130, os.path.join(a.out, '损失权重.png'))
    spec_example(a.runs, a.labels, a.data, os.path.join(a.out, '语谱图.png'))
    if os.path.exists(a.results):
        ber_fig(a.results, os.path.join(a.out, '误码率.png'))
        pesq_fig(a.results, os.path.join(a.out, '音质对比.png'))
