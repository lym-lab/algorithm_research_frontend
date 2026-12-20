import argparse
import csv
import json
import os
import time

import torch
import torch.nn.functional as F

from attacks import random_attack
from data import load_data, SegmentSampler, fixed_segments
from model import WMSystem, N_BITS
from pmsqe import SingleSrcPMSQE


def weights(k, n_ini, n_hop, w_sp_ini, pq_len):
    n_end = n_ini + 10 * n_hop
    if k < n_ini:
        w_wm, w_sp = 3.0, w_sp_ini
    elif k < n_end:
        step = (k - n_ini) // n_hop
        w_wm, w_sp = 2 - 0.1 * step, 1 + 0.1 * step
    else:
        w_wm, w_sp = 1.0, 2.0
    w_pq = min(max((k - n_end) / pq_len, 0.0), 1.0)
    return w_wm, w_sp, w_pq


def save(obj, path):
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def power_spec(x):
    X = torch.stft(x, 512, 256, 512, window=torch.hann_window(512, device=x.device).sqrt(),
                   center=True, return_complex=True)
    return X.abs().pow(2).transpose(1, 2)


def snr_db(x, y):
    return 10 * torch.log10(x.pow(2).sum(-1) / ((x - y).pow(2).sum(-1) + 1e-12))


@torch.no_grad()
def validate(net, segs, p_att, dev, bs=40):
    net.eval()
    g = torch.Generator().manual_seed(123)
    snrs, errs = [], []
    for i in range(0, len(segs), bs):
        x = segs[i:i + bs].to(dev)
        msg = torch.randint(0, 2, (x.shape[0], N_BITS), generator=g).float().to(dev)
        y, _, _ = net.embed(x, msg)
        ya, _ = random_attack(y, p_att, g)
        bits = (net.detect(ya) > 0).float()
        snrs.append(snr_db(x, y).cpu())
        errs.append((bits != msg).float().mean(1).cpu())
    net.train()
    return torch.cat(snrs).mean().item(), 100 * torch.cat(errs).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/libri.pkl')
    ap.add_argument('--attack', type=float, default=0.0)
    ap.add_argument('--pq', action='store_true', help='加PMSQE损失')
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--n_ini', type=int, default=3)
    ap.add_argument('--n_hop', type=int, default=2)
    ap.add_argument('--pq_len', type=int, default=30, help='PMSQE权重从0升到1的轮数')
    ap.add_argument('--batches', type=int, default=0, help='每轮batch数，0表示全部')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--out', default='runs/test')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no_dropout', action='store_true')
    ap.add_argument('--init', default='', help='接着训练的模型目录')
    ap.add_argument('--start_epoch', type=int, default=0)
    ap.add_argument('--snap_epoch', type=int, default=-1, help='在这一轮额外存一份模型')
    ap.add_argument('--pq_scale', type=float, default=None,)
    ap.add_argument('--pq_auto', action='store_true', help='PMSQE缩放到和MAE同量级')
    ap.add_argument('--mae_scale', type=float, default=None, help='续训时填第一次训练打印的值')
    ap.add_argument('--wsp_ini', type=float, default=None, help='第一阶段的w_sp')
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = 'cuda'
    torch.backends.cudnn.benchmark = True
    os.makedirs(a.out, exist_ok=True)
    data = load_data(a.data)
    sampler = SegmentSampler(data['train'], seed=a.seed)
    val = fixed_segments(data['val'], per_utt=1)

    net = WMSystem(dropout=not a.no_dropout).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    if a.init:
        net.load_state_dict(torch.load(os.path.join(a.init, 'last.pt'), map_location=dev))
        if os.path.exists(os.path.join(a.init, 'opt.pt')):
            opt.load_state_dict(torch.load(os.path.join(a.init, 'opt.pt'), map_location=dev))
            for pg in opt.param_groups:
                pg['lr'] = a.lr
    pmsqe = SingleSrcPMSQE().to(dev)
    w_sp_ini = 0.0 if a.attack >= 0.3 else 1.0
    if a.wsp_ini is not None:
        w_sp_ini = a.wsp_ini
    d_ber = 0.1 if a.attack == 0 else 0.5
    best_snr, best_ber = -1e9, 1e9
    state_file = os.path.join(a.out, 'best_state.json')
    if a.init and os.path.abspath(a.init) == os.path.abspath(a.out) and os.path.exists(state_file):
        best_snr, best_ber = json.load(open(state_file))
    pq_scale = a.pq_scale if a.pq_scale is not None else (None if a.pq_auto else 1.0)
    pq_file = os.path.join(a.out, 'pq_scale.txt')
    if pq_scale is None and os.path.exists(pq_file) and a.init and os.path.abspath(a.init) == os.path.abspath(a.out):
        pq_scale = float(open(pq_file).read())
    mae_scale = a.mae_scale   # 第一个batch让MAE和80*BCE相等

    new_log = not (a.init and os.path.abspath(a.init) == os.path.abspath(a.out))
    log = open(os.path.join(a.out, 'log.csv'), 'w' if new_log else 'a', newline='')
    wr = csv.writer(log)
    if new_log:
        wr.writerow(['epoch', 'w_wm', 'w_sp', 'w_pq', 'mae', 'bce', 'pmsqe', 'val_snr', 'val_ber', 'saved', 'time'])

    for k in range(a.start_epoch, a.epochs):
        if k == a.snap_epoch and k > a.start_epoch:
            snap = os.path.join(a.out, 'snap%d' % k)
            os.makedirs(snap, exist_ok=True)
            save(net.state_dict(), os.path.join(snap, 'last.pt'))
            save(opt.state_dict(), os.path.join(snap, 'opt.pt'))
        w_wm, w_sp, w_pq = weights(k, a.n_ini, a.n_hop, w_sp_ini, a.pq_len)
        if not a.pq:
            w_pq = 0.0
        t0 = time.time()
        s_mae = s_bce = s_pq = 0.0
        nb = 0
        for x in sampler:
            x = x.to(dev, non_blocking=True)
            msg = torch.randint(0, 2, (x.shape[0], N_BITS), device=dev).float()
            y, S, S_hat = net.embed(x, msg)
            ya, _ = random_attack(y, a.attack)
            logits = net.detect(ya)

            l_bce = 80 * F.binary_cross_entropy_with_logits(logits, msg)
            l_mae = F.l1_loss(S_hat, S)
            if mae_scale is None:
                mae_scale = l_bce.item() / l_mae.item()
                print('mae scale', round(mae_scale, 2))
            l_mae = mae_scale * l_mae
            if w_pq > 0:
                g = x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-5
                l_pq = pmsqe(power_spec(y / g), power_spec(x / g)).mean()
                if pq_scale is None:
                    pq_scale = l_mae.item() / l_pq.item()
                    print('pq scale', round(pq_scale, 2), flush=True)
                    open(pq_file, 'w').write(str(pq_scale))
                l_pq = pq_scale * l_pq
                l_sp = 0.5 * (l_mae + w_pq * l_pq)
            else:
                l_pq = torch.zeros((), device=dev)
                l_sp = l_mae
            loss = w_sp * l_sp + w_wm * l_bce

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            s_mae += l_mae.item(); s_bce += l_bce.item(); s_pq += l_pq.item()
            nb += 1
            if a.batches and nb >= a.batches:
                break

        v_snr, v_ber = validate(net, val, a.attack, dev)
        saved = 0
        if k >= a.n_ini:
            if (v_snr >= best_snr and v_ber <= best_ber + d_ber) or (v_ber <= best_ber and v_snr >= best_snr):
                saved = 1
                save(net.state_dict(), os.path.join(a.out, 'best.pt'))
            best_snr = max(best_snr, v_snr)
            best_ber = min(best_ber, v_ber)
            json.dump([best_snr, best_ber], open(state_file, 'w'))
        save(net.state_dict(), os.path.join(a.out, 'last.pt'))
        save(opt.state_dict(), os.path.join(a.out, 'opt.pt'))
        row = [k, w_wm, w_sp, round(w_pq, 3), s_mae / nb, s_bce / nb, s_pq / nb, v_snr, v_ber, saved, time.time() - t0]
        wr.writerow(row)
        log.flush()
        print('ep %3d  wm %.1f sp %.1f pq %.2f | mae %.4f bce %.3f pq %.3f | val SNR %.2f dB BER %.3f%% %s %.0fs'
              % (k, w_wm, w_sp, w_pq, s_mae / nb, s_bce / nb, s_pq / nb, v_snr, v_ber, '*' if saved else '', row[-1]),
              flush=True)


if __name__ == '__main__':
    main()
