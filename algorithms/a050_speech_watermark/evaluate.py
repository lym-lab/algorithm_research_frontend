import argparse
import csv
import os

import numpy as np
import torch
from pesq import pesq
from pystoi import stoi

from attacks import random_attack, ATTACKS
from data import load_data, fixed_segments
from model import WMSystem, N_BITS


def si_sdr(ref, est):
    ref = ref - ref.mean()
    est = est - est.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    t = a * ref
    return 10 * np.log10(np.sum(t ** 2) / (np.sum((est - t) ** 2) + 1e-12))


@torch.no_grad()
def run(net, segs, dev, bs=40, seed=7):
    g = torch.Generator().manual_seed(seed)
    msgs = torch.randint(0, 2, (len(segs), N_BITS), generator=g).float()
    ys = []
    for i in range(0, len(segs), bs):
        y, _, _ = net.embed(segs[i:i + bs].to(dev), msgs[i:i + bs].to(dev))
        ys.append(y.cpu())
    return msgs, torch.cat(ys)


@torch.no_grad()
def ber(net, ys, msgs, dev, attack=None, p=0.0, bs=40, seed=11):
    g = torch.Generator().manual_seed(seed)
    errs = []
    for i in range(0, len(ys), bs):
        y = ys[i:i + bs].to(dev)
        if attack is not None:
            y = ATTACKS[attack](y)
        else:
            y, _ = random_attack(y, p, g)
        bits = (net.detect(y) > 0).float().cpu()
        errs.append((bits != msgs[i:i + bs]).float().mean(1))
    return 100 * torch.cat(errs).mean().item()


def quality(x, y):
    x, y = x.numpy(), y.numpy()
    r = {'SNR': [], 'SDR': [], 'PESQ': [], 'STOI': []}
    for a, b in zip(x, y):
        r['SNR'].append(10 * np.log10(np.sum(a ** 2) / np.sum((a - b) ** 2)))
        r['SDR'].append(si_sdr(a, b))
        r['PESQ'].append(pesq(16000, a, b, 'nb'))
        r['STOI'].append(stoi(a, b, 16000))
    return {k: float(np.mean(v)) for k, v in r.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/libri.pkl')
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--ckpt', default='best.pt')
    ap.add_argument('--out', default='results')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    dev = a.device
    os.makedirs(a.out, exist_ok=True)
    segs = fixed_segments(load_data(a.data)['test'], per_utt=1)
    print('test segments:', len(segs))

    rows = []
    for run_dir in a.runs:
        net = WMSystem().to(dev)
        net.load_state_dict(torch.load(os.path.join(run_dir, a.ckpt), map_location=dev))
        net.eval()
        msgs, ys = run(net, segs, dev)
        row = {'model': os.path.basename(run_dir.rstrip('/\\'))}
        row.update(quality(segs, ys))
        for p in [0.0, 0.1, 0.2, 0.3]:
            row['BER@%d%%' % int(p * 100)] = ber(net, ys, msgs, dev, p=p)
        for name in ATTACKS:
            row['BER_' + name] = ber(net, ys, msgs, dev, attack=name)
        print(', '.join('%s=%s' % (k, v if isinstance(v, str) else round(v, 3)) for k, v in row.items()), flush=True)
        rows.append(row)

    with open(os.path.join(a.out, 'results.csv'), 'w', newline='', encoding='utf-8-sig') as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
