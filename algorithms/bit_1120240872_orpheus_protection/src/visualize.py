"""实验结果可视化(报告用图:波形/语谱图/扰动谱/指标条形图)。

用法:python src/visualize.py --exp experiments/main/main001 [--mix 原始mix路径]
生成:<exp>/fig_overview.png(波形三联)、<exp>/fig_spec.png(扰动时频)、<exp>/fig_sis.png(指标对比)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

SR = 44100


def _load_mono(p: Path):
    w, _ = sf.read(p, dtype="float32")
    return w.mean(axis=1) if w.ndim > 1 else w


def spec_db(wav, ax, title):
    from scipy import signal
    f, t, S = signal.spectrogram(wav, SR, nperseg=1024, noverlap=768)
    ax.pcolormesh(t, f, 10 * np.log10(S + 1e-10), shading="auto", cmap="magma")
    ax.set_ylabel("Hz")
    ax.set_title(title, fontsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--mix", default=None, help="原始混音 wav(缺省从 result.json 的 clip 名到 baseline/clips 找)")
    args = ap.parse_args()
    exp = Path(args.exp)
    res = json.loads((exp / "result.json").read_text()) if (exp / "result.json").exists() else {}

    mix_path = args.mix
    if mix_path is None and res.get("clip"):
        cand = exp.parents[2] / "experiments/baseline/clips" / res["clip"]
        mix_path = str(cand) if cand.exists() else None

    x = _load_mono(Path(mix_path)) if mix_path else None
    x_adv = _load_mono(exp / "x_adv.wav") if (exp / "x_adv.wav").exists() else None

    if x is not None and x_adv is not None:
        n = min(len(x), len(x_adv))
        x, x_adv = x[:n], x_adv[:n]
        d = x_adv - x
        fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
        for ax, w, t in zip(axes, [x, x_adv, d], ["原始混音 x", "受保护 x_adv", "扰动 δ"]):
            ax.plot(np.arange(n) / SR, w, lw=0.3)
            ax.set_title(t, fontsize=9)
        fig.tight_layout()
        fig.savefig(exp / "fig_overview.png", dpi=150)

        fig, axes = plt.subplots(1, 3, figsize=(12, 3))
        for ax, w, t in zip(axes, [x, x_adv, d * 50], ["x", "x_adv", "δ (×50 放大)"]):
            spec_db(w, ax, t)
        fig.tight_layout()
        fig.savefig(exp / "fig_spec.png", dpi=150)

    if res:
        keys = [k for k in res if k.startswith("SIS_")]
        vals = [res[k] for k in keys]
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(range(len(keys)), vals, color="#4c72b0")
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([k[4:] for k in keys], rotation=15, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(f"SIS 指标(SNR={res.get('SNR_dB')}dB, T={res.get('T')})", fontsize=9)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(exp / "fig_sis.png", dpi=150)
    print("图已保存到", exp)


if __name__ == "__main__":
    main()
