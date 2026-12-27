"""Extra figures for the course report (paper vs. this project).

    python scripts/make_report_figures.py --results results

Produces
    results/figures/ber_common_j8_paper_vs_ours.png
    results/figures/snr_vs_j_paper_vs_ours.png

Both read the CSVs written by ``scripts/run_experiments.py`` and the published
reference values hard-coded in ``scripts/make_report.py`` so that the figures
can never drift from the tables in the report.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from make_report import J_LABEL, PAPER_BER_COMMON, PAPER_SNR

ATTACK_ORDER = list(PAPER_BER_COMMON.keys())


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei",
        "Noto Sans CJK SC", "Source Han Sans SC", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def fig_ber(common: List[Dict[str, str]], out: Path, plt) -> None:
    ours: Dict[str, tuple[float, float]] = {}
    for r in common:
        if r["j"] == "8" and r["method"] == "TFJF-SSVR":
            ours[r["attack"]] = (float(r["ber_percent"]), float(r["ber_std"] or 0.0))

    attacks = [a for a in ATTACK_ORDER if a in ours]
    paper = [float(PAPER_BER_COMMON[a][8][3]) for a in attacks]
    mine = [ours[a][0] for a in attacks]
    err = [ours[a][1] for a in attacks]

    import numpy as np

    x = np.arange(len(attacks))
    w = 0.38
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.bar(x - w / 2, paper, w, label="论文 TFJF-SSVR (Table 6)", color="#8FA9C4")
    ax.bar(x + w / 2, mine, w, yerr=err, capsize=2.5,
           label="本项目 TFJF-SSVR（12 条语音，误差棒为标准差）", color="#2F6FA8")
    for xi, (p, m, e) in enumerate(zip(paper, mine, err)):
        ax.text(xi - w / 2, p + 0.25, f"{p:.2f}", ha="center", fontsize=7, color="#4A5A6A")
        ax.text(xi + w / 2, m + e + 0.25, f"{m:.2f}", ha="center", fontsize=7, color="#1F4E79")
    ax.set_xticks(x)
    ax.set_xticklabels(attacks, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("BER (%)")
    ax.set_title("常用攻击（CPO）误码率：论文 vs 本项目（j = 8，TFJF 自适应深度）")
    ax.set_ylim(0, max(max(paper), max(mine)) * 1.22)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[fig] {out}")


def fig_snr(grid: List[Dict[str, str]], out: Path, plt) -> None:
    rows = {int(r["j"]): float(r["snr_db"]) for r in grid if r["method"] == "TFJF-SSVR"}
    js = [j for j in (1, 2, 4, 8, 20, 40, 80, 160) if j in rows]
    labels = [J_LABEL[j] for j in js]
    paper = [float(PAPER_SNR[j][5]) for j in js]
    mine = [rows[j] for j in js]
    delta = [m - p for m, p in zip(mine, paper)]

    import numpy as np

    x = np.arange(len(js))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4),
                             gridspec_kw={"width_ratios": [1.25, 1.0]})

    ax = axes[0]
    ax.plot(x, paper, "o-", color="#8FA9C4", label="论文 Table 1（TFJF-SSVR）")
    ax.plot(x, mine, "s-", color="#2F6FA8", label="本项目（TFJF 自适应）")
    for xi, (p, m) in enumerate(zip(paper, mine)):
        ax.annotate(f"{p:.2f}", (xi, p), textcoords="offset points", xytext=(-12, 7),
                    ha="center", fontsize=7, color="#4A5A6A")
        ax.annotate(f"{m:.2f}", (xi, m), textcoords="offset points", xytext=(12, -9),
                    ha="center", fontsize=7, color="#1F4E79")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("采样间隔 j")
    ax.set_ylabel("SNR (dB)")
    ax.set_title("无攻击 SNR 随 j 的变化")
    ax.set_ylim(min(min(paper), min(mine)) - 1.2, max(max(paper), max(mine)) + 1.2)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")

    ax = axes[1]
    colors = ["#C0504D" if d < 0 else "#4F8A5B" for d in delta]
    ax.bar(x, delta, 0.55, color=colors)
    span = max(delta) - min(delta)
    for xi, d in enumerate(delta):
        ax.text(xi, d + (0.04 if d >= 0 else -0.04) * span,
                f"{d:+.2f}", ha="center",
                va="bottom" if d >= 0 else "top", fontsize=8)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("采样间隔 j")
    ax.set_ylabel("SNR 偏差 (dB)")
    ax.set_title("本项目 − 论文：偏差随 j 增大而收敛")
    ax.set_ylim(min(delta) - 0.22 * span, max(max(delta), 0) + 0.22 * span)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[fig] {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    res = Path(args.results)
    fig_dir = res / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt = setup_mpl()
    common = read_csv(res / "ber_common_attacks.csv")
    grid = read_csv(res / "snr_pesq_grid.csv")
    if common:
        fig_ber(common, fig_dir / "ber_common_j8_paper_vs_ours.png", plt)
    if grid:
        fig_snr(grid, fig_dir / "snr_vs_j_paper_vs_ours.png", plt)


if __name__ == "__main__":
    main()
