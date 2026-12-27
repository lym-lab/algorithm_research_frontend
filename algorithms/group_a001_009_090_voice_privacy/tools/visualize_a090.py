"""a090 专属可视化工具（重合成对比图：严禁对重合成音频做 pw - cw 时域相减！）。

绘制三联对比图：
  1) Original 原始语谱图 + 叠加 F0 基频轨迹
  2) B2 (McAdams) 共振峰偏移语谱图 + F0 轨迹
  3) GANmulti (或 CS-Guard-Anon) 重合成匿名语谱图 + F0 轨迹（展示新声纹共振峰结构、不同时长节奏与双语文本）
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.io import load_audio  # noqa: E402


def _mel_and_f0(wav: np.ndarray, sr: int = 16000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import librosa

    S = librosa.feature.melspectrogram(y=wav, sr=sr, n_fft=1024, hop_length=256, n_mels=80, fmax=8000)
    S_db = librosa.power_to_db(S, ref=np.max)
    f0 = librosa.yin(wav, fmin=65, fmax=400, sr=sr, frame_length=1024, hop_length=256)
    # 用短时能量掩蔽静音段 F0 噪声点
    rms = librosa.feature.rms(y=wav, frame_length=1024, hop_length=256)[0]
    n = min(len(f0), len(rms))
    f0 = f0[:n].copy()
    f0[rms[:n] < (np.percentile(rms[:n], 25) * 1.1 + 1e-6)] = np.nan
    times = librosa.times_like(S_db, sr=sr, hop_length=256)
    return S_db, f0, times


def render_resynth_comparison(
    orig_wav: str,
    b2_wav: str | None,
    gan_wav: str,
    out_png: str,
    orig_text: str = "",
    gan_text: str = "",
    title: str = "a090 Voice Anonymization: Original vs B2 (McAdams) vs GANmulti Resynthesis",
) -> str:
    import librosa.display
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    panels = [("1. Original Speech", orig_wav, orig_text)]
    if b2_wav and os.path.exists(b2_wav):
        panels.append(("2. B2 (McAdams Formant Shift)", b2_wav, ""))
    panels.append((f"{len(panels)+1}. GANmulti Resynthesized Anonymization", gan_wav, gan_text))

    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 3.1 * len(panels)), constrained_layout=True)
    if len(panels) == 1:
        axes = [axes]

    for ax, (label, wpath, txt) in zip(axes, panels):
        aud = load_audio(wpath, sr=16000)
        S_db, f0, times = _mel_and_f0(aud.wav, sr=16000)
        img = librosa.display.specshow(S_db, sr=16000, hop_length=256, x_axis="time", y_axis="mel", fmax=8000, ax=ax, cmap="magma")
        ax2 = ax.twinx()
        t_f0 = times[: len(f0)]
        ax2.plot(t_f0, f0, color="#38bdf8", lw=1.6, label="F0 (Hz)")
        ax2.set_ylim(50, 420)
        ax2.set_ylabel("F0 (Hz)", color="#0284c7", fontsize=9)
        ax2.tick_params(axis="y", labelcolor="#0284c7", labelsize=8)
        sub = f"{label}  (dur={aud.duration:.2f}s)"
        if txt:
            sub += f"  |  \"{txt[:90]}\""
        ax.set_title(sub, fontsize=10, loc="left")
        fig.colorbar(img, ax=ax, format="%+2.0f dB", pad=0.08)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True, help="原始语音路径")
    ap.add_argument("--b2", default="", help="可选：B2 (McAdams) 匿名化语音路径")
    ap.add_argument("--gan", required=True, help="GANmulti / CS-Guard-Anon 匿名化语音路径")
    ap.add_argument("--orig-text", default="")
    ap.add_argument("--gan-text", default="")
    ap.add_argument("--out", default="results/cases/a090_cs_resynth/case_resynth.png")
    args = ap.parse_args()

    p = render_resynth_comparison(
        orig_wav=args.orig,
        b2_wav=args.b2 or None,
        gan_wav=args.gan,
        out_png=args.out,
        orig_text=args.orig_text,
        gan_text=args.gan_text,
    )
    print(f"-> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
