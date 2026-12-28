"""WAKE 最小训练脚本（CPU 可跑，用于冒烟验证与自建数据微调）。

用法：
  # 1) 用内置合成音频做冒烟训练（无需任何数据集，约 10 分钟可收敛）
  python train_toy.py --data synth --steps 400 --out checkpoints/wake_toy.pt

  # 2) 用你自己的 wav 目录训练（16 kHz、1 秒切片，会自动重采样/切块）
  python train_toy.py --data wav --wav-dir /path/to/wavs --steps 20000 --lr 1e-5 --out checkpoints/wake_own.pt

说明：
  - 损失与优化流程对齐论文 2.3 节与官方 model/model.py：
    G: 10*L_perceptual + 10*MSE(wm_re, wm) + 10*BCE(D(x_wm), 0)
    D: BCE(D(x), 1) + BCE(D(x_wm), 0)
    每个 step 交替单水印 / 双水印（choice = step % 2）。
  - 官方全量训练用 3529.7 小时四数据集、8 卡；此脚本面向单机 CPU/单卡的冒烟与微调。
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from attacks import ATTACKS, apply_attack
from wake_core import Discriminator, Generator, bit_ber, wav_loss

SR = 16000
CLIP = 16000  # 1 秒


# ----------------------------------------------------------------------------- 数据
def synth_clip(rng):
    """合成"类语音"信号：基频+谐波+带通噪声+包络，用于无数据集的冒烟训练。"""
    t = np.arange(CLIP) / SR
    f0 = rng.uniform(80, 300)
    x = np.zeros(CLIP)
    for h in range(1, rng.integers(6, 14)):
        x += rng.uniform(0.3, 1.0) / h * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 6.28))
    noise = rng.normal(0, 1, CLIP)
    # 简易二阶带通（用差分近似共振峰）
    fc = rng.uniform(300, 3000)
    a = math.exp(-2 * math.pi * fc / SR)
    bp = np.zeros(CLIP)
    for n in range(2, CLIP):
        bp[n] = (1 + a) * bp[n - 1] - a * bp[n - 2] + noise[n]
    x = 0.8 * x / (np.abs(x).max() + 1e-8) + 0.2 * bp / (np.abs(bp).max() + 1e-8)
    env = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(1, 6) * t + rng.uniform(0, 6.28))
    x = x * env
    return (x / (np.abs(x).max() + 1e-8) * 0.9).astype(np.float32)


def load_wav_dir(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    clips = []
    for root, _, files in os.walk(path):
        for f in files:
            if not f.lower().endswith((".wav", ".flac")):
                continue
            try:
                y, sr = sf.read(os.path.join(root, f), dtype="float32", always_2d=True)
            except Exception:
                continue
            y = y.mean(axis=1)
            if sr != SR:
                y = resample_poly(y, SR, sr).astype(np.float32)
            for i in range(0, max(1, len(y) - CLIP + 1), CLIP):
                seg = y[i:i + CLIP]
                if len(seg) == CLIP:
                    clips.append(seg.astype(np.float32))
    if not clips:
        raise RuntimeError(f"在 {path} 下没有找到可用的 16 kHz/1 秒音频片段")
    return np.stack(clips)


def make_batch(pool, bs, rng, device):
    idx = rng.integers(0, len(pool), bs)
    x = torch.from_numpy(pool[idx]).to(device)
    return x / (x.abs().max(dim=1, keepdim=True).values + 1e-8) * 0.9


# ----------------------------------------------------------------------------- 评估
@torch.no_grad()
def quick_eval(gen, pool, rng, device, n=8, attack="NA"):
    gen.eval()
    bers, bers_wrong = [], []
    for _ in range(n):
        x = make_batch(pool, 1, rng, device)
        wm = torch.randint(0, 2, (1, 32)).float().to(device)
        key = torch.randint(1, 10, (8,)).float().to(device)
        key_w = torch.randint(1, 10, (8,)).float().to(device)
        while torch.equal(key, key_w):
            key_w = torch.randint(1, 10, (8,)).float().to(device)
        xw, _ = gen.encode(x, wm, key)
        xa = apply_attack(xw, attack, seed=int(rng.integers(1 << 30)))
        r, _ = gen.decode(xa, key)
        rw, _ = gen.decode(xa, key_w)
        bers.append(bit_ber(r, wm))
        bers_wrong.append(bit_ber(rw, wm))
    gen.train()
    return float(np.mean(bers)), float(np.mean(bers_wrong))


# ----------------------------------------------------------------------------- 主流程
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=["synth", "wav"], default="synth")
    p.add_argument("--wav-dir", default="")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--bs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--num-bit", type=int, default=32)
    p.add_argument("--num-layers", type=int, default=8)
    p.add_argument("--wrong-key-weight", type=float, default=0.0,
                   help="论文式(3)的错误密钥约束权重（官方发布代码默认未启用）")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--gan", type=int, default=1, help="1=启用对抗损失（论文默认），0=关闭以省内存")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init", default="", help="从已有 ckpt 继续训练（续训/迁移）")
    p.add_argument("--out", default="checkpoints/wake_toy.pt")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] device={device}, steps={args.steps}, data={args.data}")

    if args.data == "synth":
        pool = np.stack([synth_clip(rng) for _ in range(600)])
        val = np.stack([synth_clip(rng) for _ in range(20)])
    else:
        pool = load_wav_dir(args.wav_dir)
        perm = rng.permutation(len(pool))
        n_val = max(8, len(pool) // 50)
        val, pool = pool[perm[:n_val]], pool[perm[n_val:]]
        print(f"[info] train clips={len(pool)}, val clips={len(val)}")

    gen = Generator(sample_rate=SR, num_bit=args.num_bit, num_layers=args.num_layers).to(device)
    dis = Discriminator(32, 1).to(device)
    if args.init:
        from wake_core import load_generator_from_ckpt
        _g, _info = load_generator_from_ckpt(args.init, device)
        gen.load_state_dict(_g.state_dict())
        print(f"[init] 从 {args.init} 继续训练（source={_info['source']}, step={_info['step']}）")
    opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr)
    opt_d = torch.optim.Adam(dis.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss()
    mse = nn.MSELoss()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        x = make_batch(pool, args.bs, rng, device)
        wm = torch.randint(0, 2, (args.bs, args.num_bit)).float().to(device)
        key = torch.randint(1, 10, (args.num_layers,)).float().to(device)
        double = (step % 2 == 1)
        attack = ATTACKS[int(rng.integers(0, len(ATTACKS)))]
        attack1 = ATTACKS[int(rng.integers(0, len(ATTACKS)))]

        # ---------------- 前向（每步只走单水印或双水印之一，与论文训练策略一致） ----------------
        xw, _ = gen.encode_grad(x, wm, key)
        xw_a = apply_attack(xw, attack, seed=int(rng.integers(1 << 30)))
        rec, _ = gen.decode_grad(xw_a, key)
        targets = [(xw, wm, rec)]

        if double:
            wm1 = torch.randint(0, 2, (args.bs, args.num_bit)).float().to(device)
            key1 = torch.randint(1, 10, (args.num_layers,)).float().to(device)
            while torch.equal(key, key1):
                key1 = torch.randint(1, 10, (args.num_layers,)).float().to(device)
            xw2, _ = gen.encode_grad(xw, wm1, key1)
            xw2_a = apply_attack(xw2, attack1, seed=int(rng.integers(1 << 30)))
            rec0, _ = gen.decode_grad(xw2_a, key)
            rec1, _ = gen.decode_grad(xw2_a, key1)
            targets.append((xw2, None, None))
            extra = (rec0, wm, rec1, wm1)
        else:
            extra = None

        # ---------------- 判别器 ----------------
        if args.gan:
            loss_d = bce(dis(x.unsqueeze(1)), torch.ones(args.bs, 1))
            for wav_i, _, _ in targets:
                loss_d = loss_d + bce(dis(wav_i.detach().unsqueeze(1)), torch.zeros(args.bs, 1))
            opt_d.zero_grad()
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(dis.parameters(), 1.0)
            opt_d.step()
        else:
            loss_d = torch.zeros(())

        # ---------------- 生成器 ----------------
        loss_g = torch.zeros((), device=device)
        for wav_i, wm_i, rec_i in targets:
            loss_g = loss_g + 10 * wav_loss(x, wav_i, device=device)
            if args.gan:
                d_g = dis(wav_i.unsqueeze(1))
                loss_g = loss_g + 10 * bce(d_g, torch.zeros_like(d_g))
        loss_g = loss_g + 10 * mse(rec, wm)
        if extra is not None:
            rec0, wm0, rec1, wm1 = extra
            loss_g = loss_g + 10 * mse(rec0, wm0) + 10 * mse(rec1, wm1)

        if args.wrong_key_weight > 0:
            wrong = torch.randint(1, 10, (args.num_layers,)).float().to(device)
            while torch.equal(wrong, key):
                wrong = torch.randint(1, 10, (args.num_layers,)).float().to(device)
            rec_w, _ = gen.decode_grad(xw_a, wrong)
            # max(0, wl2 - BCE(wm, wm_wrong))，wl2 = 0.01
            loss_g = loss_g + args.wrong_key_weight * torch.clamp(
                0.01 - bce(rec_w, wm), min=0.0)

        opt_g.zero_grad()
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        opt_g.step()

        if step % 10 == 0 or step == 1:
            print(f"step {step:5d} | G {loss_g.item():8.3f} | D {loss_d.item():6.3f} | "
                  f"attack {attack:2s} double={int(double)} | {time.time() - t0:6.1f}s")

        if step % args.eval_every == 0 or step == args.steps:
            ber, ber_w = quick_eval(gen, val, rng, device)
            print(f"[eval] step {step}: BER(correct key)={ber:.4f}  BER(wrong key)={ber_w:.4f}")
            torch.save({"generator": gen.state_dict(),
                        "config": {"sample_rate": SR, "num_bit": args.num_bit,
                                   "n_fft": 1000, "hop_length": 400,
                                   "num_layers": args.num_layers},
                        "step": step, "ber": ber, "ber_wrong_key": ber_w},
                       args.out)
            print(f"[save] {args.out}")

    print(f"[done] {args.steps} steps in {(time.time() - t0) / 60:.1f} min -> {args.out}")


if __name__ == "__main__":
    main()
