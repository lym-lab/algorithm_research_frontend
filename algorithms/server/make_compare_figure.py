"""把七方法对比总表画成图（供报告用）。

输入: results/a040_full/summary_all.csv
输出: results/a040_full/compare_heatmap.png   —— 存活率矩阵（方法 x 攻击）
      results/a040_full/compare_bars.png      —— 各攻击下方法存活率分组柱状图

说明：sur__<attack> = 攻击后仍被正确判为"有水印"的比例（绝对阈值判据）。
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ATTACKS = ["snac_24", "gaussian", "amplitude", "lowpass", "resample"]
LABEL = {"snac_24": "SNAC 24k\n(神经编解码)", "gaussian": "高斯噪声\n60dB",
         "amplitude": "幅度 ×0.5\n(响度归一化)", "lowpass": "低通 4kHz", "resample": "重采样 16k"}
ORDER = ["Latent-Joint", "Latent-Cluster", "Latent-PCA", "Latent-Random",
         "AudioSeal", "WavMark", "SilentCipher"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/a040_full/summary_all.csv")
    ap.add_argument("--out", default="results/a040_full")
    a = ap.parse_args()

    df = pd.read_csv(a.csv).set_index("method").reindex(ORDER)
    mat = df[[f"sur__{k}" for k in ATTACKS]].values.astype(float)

    # 1) 热力图
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(ATTACKS)), [LABEL[k] for k in ATTACKS], fontsize=9)
    ax.set_yticks(range(len(ORDER)), ORDER, fontsize=9)
    for i in range(len(ORDER)):
        for j in range(len(ATTACKS)):
            v = mat[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.55 else "black")
    ax.set_title("Watermark survival rate after each attack (n=10, LibriSpeech, 5 s clips)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="survival (detected / 10)")
    fig.tight_layout()
    p1 = Path(a.out) / "compare_heatmap.png"
    fig.savefig(p1, bbox_inches="tight"); plt.close(fig)
    print("saved", p1)

    # 2) 分组柱状图
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=160)
    x = np.arange(len(ATTACKS)); w = 0.11
    colors = plt.get_cmap("tab10").colors
    for i, m in enumerate(ORDER):
        ax.bar(x + (i - 3) * w, mat[i], width=w, label=m, color=colors[i % 10])
    ax.set_xticks(x, [LABEL[k] for k in ATTACKS], fontsize=9)
    ax.set_ylabel("survival rate")
    ax.set_ylim(0, 1.05); ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=4, fontsize=8, loc="upper right", bbox_to_anchor=(1, 1.13))
    ax.set_title("Detection survival by attack: latent-space methods vs. waveform baselines", fontsize=10)
    fig.tight_layout()
    p2 = Path(a.out) / "compare_bars.png"
    fig.savefig(p2, bbox_inches="tight"); plt.close(fig)
    print("saved", p2)


if __name__ == "__main__":
    main()
