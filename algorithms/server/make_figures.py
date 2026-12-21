"""生成报告用的处理前后对比图（波形 + 频谱 + 残差 + 平台压缩后）。

对应评分里的"案例可视化与结果分析"。四行分别是：
  原始音频 / 加水印后 / 残差（水印本身）/ 经 AMR-NB 压缩后
每一行画波形和声谱图，残差那一行能直接看出水印有多小、分布在哪。

用法：
    python server/make_figures.py --input data/wild/wild_01.wav --out results/figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a040_service import A040Service  # noqa: E402
from bonus_chain import apply_chain  # noqa: E402
from common import load_audio_any  # noqa: E402

VIS_SR = 16000


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default=str(root / "results" / "figures"))
    ap.add_argument("--view", default="snac_24")
    ap.add_argument("--chain", default="amr_nb_12k2", help="用哪条平台链路做对比")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--target_sdr", type=float, default=42.0)
    ap.add_argument("--steps", type=int, default=150)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    import torchaudio

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    svc = A040Service()
    wm = svc.get_model(args.view, "cluster", 1.5, 1.5, args.steps, args.target_sdr)

    wav, sr = load_audio_any(Path(args.input))
    wav = wav[:, : int(sr * args.seconds)]
    marked, _ = wm.embed(wav, sr)
    msr = int(wm.wm_sr)
    attacked = apply_chain(marked, msr, args.chain)

    def to_vis(x, x_sr):
        y = torchaudio.functional.resample(x, x_sr, VIS_SR)[0].numpy()
        return y

    orig_v = to_vis(wav, sr)
    mark_v = to_vis(marked, msr)
    att_v = to_vis(attacked, msr)
    n = min(len(orig_v), len(mark_v), len(att_v))
    orig_v, mark_v, att_v = orig_v[:n], mark_v[:n], att_v[:n]
    resid_v = mark_v - orig_v

    def score(x, x_sr):
        return float(np.median(list(wm.margins(x, x_sr).values())))

    panels = [
        (f"Original  (score {score(wav, sr):+.2f})", orig_v),
        (f"Watermarked  (score {score(marked, msr):+.2f})", mark_v),
        (f"Residual = watermarked - original  (SNR {10 * np.log10(np.mean(orig_v ** 2) / max(np.mean(resid_v ** 2), 1e-20)):.1f} dB)", resid_v),
        (f"After {args.chain}  (score {score(attacked, msr):+.2f})", att_v),
    ]

    fig, axs = plt.subplots(len(panels), 2, figsize=(13, 2.6 * len(panels)))
    t = np.arange(n) / VIS_SR
    for i, (title, sig) in enumerate(panels):
        axs[i, 0].plot(t, sig, lw=0.4, color="#3b6ea5")
        axs[i, 0].set_title(title, fontsize=10)
        axs[i, 0].set_xlim(0, t[-1])
        axs[i, 0].set_ylabel("amplitude", fontsize=8)
        axs[i, 1].specgram(sig, Fs=VIS_SR, NFFT=1024, noverlap=768, cmap="magma")
        axs[i, 1].set_title("spectrogram", fontsize=9)
        axs[i, 1].set_ylabel("Hz", fontsize=8)
    axs[-1, 0].set_xlabel("seconds", fontsize=8)
    axs[-1, 1].set_xlabel("seconds", fontsize=8)
    fig.suptitle(f"Latent-Mark ({args.view}) on {Path(args.input).name}", fontsize=12)
    fig.tight_layout()
    path = out / f"compare_{Path(args.input).stem}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)

    print(f"已写入 {path}")
    print("四行分别是：原始 / 加水印 / 残差 / 平台压缩后")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
