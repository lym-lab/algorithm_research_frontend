# -*- coding: utf-8 -*-
"""案例可视化：从本地 CSV 生成 3 张图（alpha 梯度 / 多参考 / 隐私-效用 trade-off）。"""
import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

BASE = r"C:/Users/admin/WorkBuddy/2026-12-14-14-41-25"
OUT = os.path.join(BASE, "experiments", "figures")
os.makedirs(OUT, exist_ok=True)

RED = "#c0392b"   # 参考（隐私，主色）
BLUE = "#2980b9"  # 源 / 效用
GREEN = "#27ae60" # EER
ORANGE = "#e67e22"


# ---------- 图1：alpha 梯度 ----------
def read_alpha():
    p = os.path.join(BASE, "experiments", "alpha_gradient", "metrics_spk_sim.csv")
    rows = list(csv.reader(open(p, encoding="utf-8")))[1:]
    alphas = [float(r[0]) for r in rows]
    src = [float(r[1]) for r in rows]
    ref = [float(r[2]) for r in rows]
    return alphas, src, ref

alphas, src, ref = read_alpha()
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.plot(alphas, ref, "o-", color=RED, label="SECS(参考→匿名)", linewidth=2, markersize=6)
ax.plot(alphas, src, "s--", color=BLUE, label="SECS(源→匿名)", linewidth=2, markersize=6)
ax.axhline(0.101, color="gray", linestyle=":", linewidth=1.5, label="基线：源与参考相似度 0.101")
ax.annotate("拐点 α≈0.7", xy=(0.7, ref[3]), xytext=(0.72, 0.525),
            arrowprops=dict(arrowstyle="->", color=ORANGE), color=ORANGE, fontsize=10, fontweight="bold")
ax.set_xlabel("alpha（匿名化强度系数，越小匿名化越强）")
ax.set_ylabel("余弦相似度 (SECS)")
ax.set_title("匿名化强度随 alpha 的变化（CAMPPlus 说话人嵌入）")
ax.invert_xaxis()
ax.set_ylim(0, 0.65)
ax.legend(loc="lower left")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig1_alpha_gradient.png"), dpi=200)
plt.close()
print("saved fig1")


# ---------- 图2：多参考 ----------
def read_multiref():
    p = os.path.join(BASE, "experiments", "multiref", "metrics_multiref.csv")
    rows = list(csv.reader(open(p, encoding="utf-8")))[1:]
    d = defaultdict(list)
    for r in rows:
        d[r[0]].append(r)
    return d

d = read_multiref()
configs = ["single", "multi"]
labels = ["单参考", "多参考"]
max_ref = [np.mean([float(r[6]) for r in d[c]]) for c in configs]
secs_src = [np.mean([float(r[2]) for r in d[c]]) for c in configs]
x = np.arange(2)
w = 0.35
fig, ax = plt.subplots(figsize=(6.2, 4.6))
b1 = ax.bar(x - w / 2, max_ref, w, label="max(参考相似度)", color=RED)
b2 = ax.bar(x + w / 2, secs_src, w, label="SECS(源→匿名)", color=BLUE)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("余弦相似度")
ax.set_title("单参考 vs 多参考匿名化（alpha=0.8）")
ax.set_ylim(0, 0.75)
ax.legend()
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
            f"{b.get_height():.3f}", ha="center", fontsize=10)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig2_multiref.png"), dpi=200)
plt.close()
print("saved fig2")


# ---------- 图3：隐私-效用 trade-off ----------
def read_metrics():
    secs = list(csv.reader(open(os.path.join(BASE, "experiments", "metrics", "metrics_secs.csv"), encoding="utf-8")))[1:]
    wer = list(csv.reader(open(os.path.join(BASE, "experiments", "metrics", "metrics_wer.csv"), encoding="utf-8")))[1:]
    eer = list(csv.reader(open(os.path.join(BASE, "experiments", "metrics", "metrics_eer.csv"), encoding="utf-8")))[1:]
    secs_ref = defaultdict(list)
    for r in secs:
        secs_ref[r[2]].append(float(r[4]))
    wer_d = defaultdict(list)
    for r in wer:
        wer_d[r[1]].append(float(r[2]))
    eer_d = {r[0]: float(r[3]) for r in eer}
    return secs_ref, wer_d, eer_d

secs_ref, wer_d, eer_d = read_metrics()
alphas2 = ["0.8", "0.6"]
ref_means = [np.mean(secs_ref[a]) for a in alphas2]
wer_means = [np.mean(wer_d[a]) for a in alphas2]
eer_vals = [eer_d[a] for a in alphas2]

fig, ax1 = plt.subplots(figsize=(6.2, 4.6))
x = np.arange(2)
ax1.plot(x, ref_means, "o-", color=RED, label="SECS(参考→匿名)  ↓隐私", linewidth=2, markersize=7)
ax1.plot(x, wer_means, "s-", color=BLUE, label="WER  ↑效用损失", linewidth=2, markersize=7)
ax1.set_xticks(x)
ax1.set_xticklabels([f"α={a}" for a in alphas2])
ax1.set_ylabel("SECS / WER")
ax1.set_ylim(0, 1)
ax1.grid(alpha=0.3)
ax2 = ax1.twinx()
ax2.plot(x, eer_vals, "^--", color=GREEN, label="EER", linewidth=2, markersize=7)
ax2.set_ylabel("EER", color=GREEN)
ax2.set_ylim(0, 0.6)
ax2.tick_params(axis="y", labelcolor=GREEN)
ax1.set_title("隐私—效用 trade-off（α 0.8 → 0.6）")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig3_tradeoff.png"), dpi=200)
plt.close()
print("saved fig3")

print("ALL_DONE ->", OUT)
