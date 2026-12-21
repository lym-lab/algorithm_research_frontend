"""单文件水印嵌入（闭环核心）。

流程：
    读音频 -> 取 mid 声道 -> 重采样至模型 sr -> 分块(seg_len, hop=seg_len/2)
    -> 每块 peak 归一化后送入 Encoder 得残差 -> 反归一化 -> Hann 窗重叠相加
    -> 回到原采样率 -> 写回原声道数/位深 -> 输出 SNR

用法：
    python -m a054_dear.embed --ckpt checkpoints/run/latest.pt --in in.wav --out wm.wav \
        --payload "hello A054" --strength 1.0
"""
from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, Optional

import numpy as np
import torch

from .audio import load_audio, resample, save_audio, snr_db
from .wm import bits_to_pm1, payload_to_bits


def _hann(n: int) -> np.ndarray:
    return np.hanning(n + 2)[1:-1].astype(np.float32)


def _prep_segment(seg: np.ndarray) -> tuple[np.ndarray, float, float]:
    """去均值 + 峰值归一化到 0.9（与训练一致），返回 (归一化信号, 均值, 峰值增益)。"""
    mu = float(seg.mean())
    x = seg - mu
    peak = float(np.abs(x).max())
    gain = (0.9 / peak) if peak > 1e-6 else 1.0
    return (x * gain).astype(np.float32), mu, gain


@torch.no_grad()
def embed_signal(model, y: np.ndarray, sr: int, bits: np.ndarray,
                 strength: float = 1.0, device: str = "cuda",
                 hop_ratio: float = 0.5, batch_segs: int = 4) -> tuple[np.ndarray, Dict]:
    """y: (n,) 或 (n,ch) 原采样率音频；返回 (含水印音频, 信息字典)。"""
    model_sr = model.sr
    seg_len = model.seg_len
    hop = max(1, int(seg_len * hop_ratio))

    y = np.asarray(y, dtype=np.float32)
    stereo = y.ndim == 2 and y.shape[1] > 1
    mid = y.mean(axis=1) if stereo else y.reshape(-1)
    x = resample(mid, sr, model_sr) if sr != model_sr else mid.copy()
    n = len(x)

    n_seg = 1 if n <= seg_len else int(np.ceil((n - seg_len) / hop)) + 1
    padded_len = (n_seg - 1) * hop + seg_len
    xp = np.zeros(padded_len, dtype=np.float32)
    xp[:n] = x

    win = _hann(seg_len)
    acc = np.zeros(padded_len, dtype=np.float32)
    wsum = np.zeros(padded_len, dtype=np.float32)
    w_bits = bits_to_pm1(bits)
    W = torch.from_numpy(np.tile(w_bits, (min(batch_segs, n_seg), 1))).to(device)

    for s in range(0, n_seg, batch_segs):
        idx = list(range(s, min(s + batch_segs, n_seg)))
        segs = []
        for i in idx:
            seg = xp[i * hop: i * hop + seg_len]
            seg_n, _mu, _g = _prep_segment(seg)
            segs.append(torch.from_numpy(seg_n))
        bx = torch.stack(segs).unsqueeze(1).to(device)          # (b,1,seg_len)
        wb = W[: len(idx)]
        aw = model.embed_waveform(bx, wb, strength=strength)     # (b,1,seg_len)
        res = (aw - bx).squeeze(1).cpu().numpy()
        for j, i in enumerate(idx):
            seg = xp[i * hop: i * hop + seg_len]
            _sn, _mu, g = _prep_segment(seg)
            r = res[j] / g                                       # 反归一化
            st = i * hop
            acc[st: st + seg_len] += r * win
            wsum[st: st + seg_len] += win

    denom = np.maximum(wsum, 1e-3)
    res_full = acc / denom
    x_w = xp[:n] + res_full[:n].astype(np.float32)

    # 回到原采样率
    if sr != model_sr:
        mid_w = resample(x_w, model_sr, sr)
    else:
        mid_w = x_w
    mid_w = mid_w[: len(mid)]

    if stereo:
        delta = (mid_w - mid).astype(np.float32)
        out = np.clip(y + delta[:, None], -1.0, 1.0)
    else:
        out = np.clip(mid_w, -1.0, 1.0)

    info = {
        "sr": sr, "model_sr": model_sr, "samples": int(len(mid)),
        "segments": int(n_seg), "seg_len": int(seg_len), "hop": int(hop),
        "strength": float(strength), "bits": int(len(bits)),
        "snr_db": snr_db(y, out),
    }
    return out.astype(np.float32), info


def load_model(ckpt_path: str, device: str = "cuda", with_ir: bool = False):
    from .model import build_model
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ck["cfg"]
    model = build_model(cfg, ir_bank=None)
    state = ck.get("model", ck)
    # 允许加载不含失真层 buffer 的部署权重
    missing, unexpected = model.load_state_dict(state, strict=False)
    # 部署/评测时使用训练末段的模式：free（残差幅度由学到的 gain 决定，对应论文的 SNR 目标）。
    # 若用 energy 模式会把残差重新拉到固定能量，保真度会与训练报告不一致。
    if hasattr(model.encoder, "set_norm_mode") and cfg.get("enc_norm") == "energy":
        model.encoder.set_norm_mode("free")
    model.to(device).eval()
    return model, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--payload", default="A054-DeAR")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--n-bits", type=int, default=None)
    ap.add_argument("--segment-start", type=float, default=None,
                    help="从指定秒数起嵌入一段完整模型长度的音频，并以模型采样率输出")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.segment_start is not None:
        if not math.isfinite(args.segment_start) or args.segment_start < 0:
            ap.error("--segment-start 必须是有限非负数")
        if os.path.splitext(args.out)[1].lower() not in (".wav", ".flac"):
            ap.error("--segment-start 的 24-bit 输出需要 WAV 或 FLAC")
    model, cfg = load_model(args.ckpt, args.device)
    n_bits = args.n_bits or cfg["n_bits"]
    y, sr = load_audio(args.inp, sr=None, mono=False)
    if args.segment_start is not None:
        y = resample(y, sr, model.sr)
        sr = model.sr
        start = round(args.segment_start * sr)
        y = y[start:start + model.seg_len]
        if len(y) != model.seg_len:
            ap.error("起点之后的音频不足一段模型长度")
    bits = payload_to_bits(args.payload, n_bits)
    out, info = embed_signal(model, y, sr, bits, strength=args.strength, device=args.device)

    # 保持原始位深（默认 16bit）
    import soundfile as sf
    subtype = sf.info(args.inp).subtype or "PCM_16"
    if args.segment_start is not None:
        subtype = "PCM_24"
    save_audio(args.out, out, sr, subtype=subtype)
    info["bits_hex"] = "".join(str(int(b)) for b in bits)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if info["snr_db"] < 15:
        print("[warn] SNR 偏低，可降低 --strength 后重试")


if __name__ == "__main__":
    main()
