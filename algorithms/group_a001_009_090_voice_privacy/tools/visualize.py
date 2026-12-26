"""案例可视化：波形 / 语谱图 / 差值语谱图 / 指标对照（论文图与报告用）。

python tools/visualize.py --clean a.wav --protected b.wav --out results/cases/xxx
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from src.core.config import CONFIG  # noqa: E402
from src.core.io import load_audio  # noqa: E402
from src.core.metrics import pesq_score, snr_db, stoi_score  # noqa: E402

for _f in ("Microsoft YaHei", "SimHei", "DejaVu Sans"):
    try:
        font_manager.findfont(_f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_f]
        break
    except Exception:  # noqa: BLE001
        continue
plt.rcParams["axes.unicode_minus"] = False


def _spec(x: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256):
    import librosa

    s = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop))
    return 20 * np.log10(np.maximum(s, 1e-8))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--protected", required=True)
    ap.add_argument("--out", default="results/cases/case")
    ap.add_argument("--title", default="E2E-VGuard 保护效果")
    args = ap.parse_args()

    c = load_audio(args.clean, sr=CONFIG.metric_sr)
    p = load_audio(args.protected, sr=CONFIG.metric_sr)
    # SNR 在"保护时的采样率"上算（D005）；PESQ/STOI 需要 16 kHz
    c_native = load_audio(args.clean, sr=None)
    p_native = load_audio(args.protected, sr=None)
    n = min(len(c.wav), len(p.wav))
    cw, pw = c.wav[:n], p.wav[:n]
    t = np.arange(n) / c.sr

    os.makedirs(args.out, exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), constrained_layout=True)

    axes[0].plot(t, cw, lw=0.4, color="#4f8cff", label="原始")
    axes[0].plot(t, pw, lw=0.4, color="#ff8a3d", alpha=0.75, label="受保护")
    axes[0].set_title(f"{args.title} — 波形")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].set_ylabel("幅值")

    axes[1].plot(t, pw - cw, lw=0.4, color="#37d399")
    axes[1].set_title(f"扰动 δ = x' − x（峰值 {np.max(np.abs(pw - cw)):.4f}，ε = {CONFIG.epsilon():.4f}）")
    axes[1].set_ylabel("δ")

    s1, s2 = _spec(cw, c.sr), _spec(pw, p.sr)
    m = min(s1.shape[1], s2.shape[1])

    def _show(ax, spec, title, cmap, vmin, vmax):
        im = ax.imshow(spec[:, :m], origin="lower", aspect="auto", cmap=cmap,
                       vmin=vmin, vmax=vmax, extent=[0, m * 256 / c.sr, 0, c.sr / 2])
        ax.set_title(title)
        ax.set_ylabel("频率 (Hz)")
        fig.colorbar(im, ax=ax, pad=0.01, fraction=0.02)

    _show(axes[2], s2, "受保护语音语谱图 (dB)", "magma", s1.min(), s1.max())
    _show(axes[3], s2[:, :m] - s1[:, :m], "差值语谱图（扰动落在哪些频带）", "coolwarm", -40, 40)
    axes[3].set_xlabel("时间 (s)")

    fig.savefig(os.path.join(args.out, "case.png"), dpi=140)
    plt.close(fig)

    metrics = {
        "snr_db": round(snr_db(c_native.wav, p_native.wav[: len(c_native.wav)]), 3),
        "pesq": round(pesq_score(cw, pw, sr=c.sr, mode=CONFIG.pesq_mode), 4),
        "stoi": round(stoi_score(cw, pw, sr=c.sr), 4),
        "peak_perturbation": round(float(np.max(np.abs(pw - cw))), 5),
        "epsilon": CONFIG.epsilon(),
        "duration_s": round(n / c.sr, 3),
        "snr_sr": c_native.sr,
    }
    fig2, ax = plt.subplots(figsize=(6, 3.2), constrained_layout=True)
    keys = ["snr_db", "stoi"]
    vals = [metrics["snr_db"] / 20.0, metrics["stoi"]]
    ax.bar(["SNR (÷20)", "STOI"], vals, color=["#4f8cff", "#37d399"])
    ax.set_ylim(0, 1.2)
    ax.set_title("不可感知性指标（归一化展示，原始值见 metrics.json）")
    fig2.savefig(os.path.join(args.out, "metrics.png"), dpi=140)
    plt.close(fig2)

    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
