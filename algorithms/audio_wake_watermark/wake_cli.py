"""WAKE 命令行工具：给任意 wav 嵌入 / 提取 32-bit 水印。

嵌入：
  python wake_cli.py embed --in test.wav --out out_wm.wav \
      --payload 10110011100011110000111100001111 --key 1,9,3,4,5,6,2,8 [--ckpt checkpoints/wake_toy.pt]

提取：
  python wake_cli.py extract --in out_wm.wav \
      --payload 10110011100011110000111100001111 --key 1,9,3,4,5,6,2,8 [--ckpt ...] [--wrong-key 1,1,1,1,1,1,1,1]

不使用 --payload 时随机生成；不使用 --key 时随机生成。长音频按 1 秒分块处理。
"""
import argparse
import os

import numpy as np
import soundfile as sf
import torch

from wake_core import Generator, load_generator_from_ckpt

SR = 16000
CLIP = 16000


def load_audio(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        y = resample_poly(y, SR, sr).astype(np.float32)
    return y


def to_chunks(y, pad=True):
    n = len(y) // CLIP
    chunks = [y[i * CLIP:(i + 1) * CLIP] for i in range(n)]
    rest = y[n * CLIP:]
    if pad and len(rest) > 0:
        chunks.append(np.pad(rest, (0, CLIP - len(rest))))
    if not chunks:
        chunks = [np.pad(y, (0, CLIP - len(y)))]
    return torch.from_numpy(np.stack(chunks)).float()


def parse_payload(s, num_bit):
    if s is None:
        rnd = torch.randint(0, 2, (num_bit,)).float()
        return rnd.view(1, -1), "".join(str(int(b)) for b in rnd)
    bits = [c for c in s if c in "01"]
    assert len(bits) == num_bit, f"payload 需要 {num_bit} bit，收到 {len(bits)}"
    return torch.tensor([[float(b) for b in bits]]), "".join(bits)


def parse_key(s, num_layers):
    if s is None:
        return torch.randint(1, 10, (num_layers,)).float()
    k = [int(v) for v in s.replace(" ", "").split(",") if v != ""]
    assert len(k) == num_layers, f"key 需要 {num_layers} 个 1~9 的整数，收到 {len(k)}"
    return torch.tensor([float(v) for v in k])


def load_model(ckpt, device):
    if ckpt and os.path.exists(ckpt):
        gen, info = load_generator_from_ckpt(ckpt, device)
        print(f"[info] 载入 {ckpt} (source={info['source']}, step={info['step']}, "
              f"val BER={info['ber']}, missing={info['missing']}, unexpected={info['unexpected']})")
        return gen
    print("[warn] 未找到 checkpoint，使用随机初始化模型（输出无意义，仅用于检查链路）")
    gen = Generator()
    return gen.eval().to(device)


def ber(pred, target):
    return float(((pred > 0.5).float() - target).abs().sum() / target.numel())


def cmd_embed(args):
    device = torch.device("cpu")
    gen = load_model(args.ckpt, device)
    y = load_audio(args.inp)
    chunks = to_chunks(y)
    msg, bits = parse_payload(args.payload, 32)
    key = parse_key(args.key, 8)
    outs = []
    with torch.no_grad():
        for i in range(chunks.shape[0]):
            wm, _ = gen.encode(chunks[i:i + 1], msg, key)
            outs.append(wm)
    y_wm = torch.cat(outs, dim=0).reshape(-1).numpy()
    y_wm = y_wm[:len(y)]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    sf.write(args.out, y_wm, SR)
    snr = 10 * np.log10(np.sum(y ** 2) / (np.sum((y - y_wm) ** 2) + 1e-12))
    print(f"[embed] {args.inp} -> {args.out} | 时长 {len(y)/SR:.2f}s | 分块 {chunks.shape[0]}")
    print(f"[embed] payload={bits}")
    print(f"[embed] key={[int(v) for v in key.tolist()]}")
    print(f"[embed] 嵌入后 SNR = {snr:.2f} dB")
    return bits


def cmd_extract(args):
    device = torch.device("cpu")
    gen = load_model(args.ckpt, device)
    y = load_audio(args.inp)
    chunks = to_chunks(y)
    msg, bits = parse_payload(args.payload, 32)
    key = parse_key(args.wrong_key if args.wrong_key else args.key, 8)
    logits = []
    with torch.no_grad():
        for i in range(chunks.shape[0]):
            r, _ = gen.decode(chunks[i:i + 1], key)
            logits.append(r)
    mean = torch.cat(logits, dim=0).mean(dim=0, keepdim=True)
    dec = "".join(str(int(b > 0.5)) for b in mean[0])
    print(f"[extract] {args.inp} | 分块 {len(logits)}")
    print(f"[extract] 期望 payload = {bits}")
    print(f"[extract] 解出 payload = {dec}")
    print(f"[extract] BER = {ber(mean, msg):.4f}  ({int(ber(mean, msg) * 32)}/32 bit 错误)")
    print(f"[extract] 使用 key = {[int(v) for v in key.tolist()]}"
          + ("（错误密钥）" if args.wrong_key else ""))
    return dec


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("embed")
    e.add_argument("--in", dest="inp", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--payload", default=None)
    e.add_argument("--key", default=None)
    e.add_argument("--ckpt", default="checkpoints/wake_toy.pt")

    x = sub.add_parser("extract")
    x.add_argument("--in", dest="inp", required=True)
    x.add_argument("--payload", default=None)
    x.add_argument("--key", default=None)
    x.add_argument("--wrong-key", default=None)
    x.add_argument("--ckpt", default="checkpoints/wake_toy.pt")

    args = p.parse_args()
    if args.cmd == "embed":
        cmd_embed(args)
    else:
        cmd_extract(args)


if __name__ == "__main__":
    main()
