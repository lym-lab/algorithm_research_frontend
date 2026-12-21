"""Visualize batch speech-watermarking metrics.

Example:
    python visualize_batch_results.py --input result/batch_results/results.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


def configure_chinese_font() -> None:
    """Register a Windows Chinese font so titles and labels render correctly."""
    candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf"),
    ]
    for font_path in candidates:
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            family = font_manager.FontProperties(fname=str(font_path)).get_name()
            matplotlib.rcParams["font.family"] = "sans-serif"
            matplotlib.rcParams["font.sans-serif"] = [family, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return


configure_chinese_font()


ATTACKS = ["NoAttack", "AS", "AWGN", "LPF", "RQ", "RS", "MP3"]
LABELS = {"NoAttack": "No attack", "AS": "AS", "AWGN": "AWGN", "LPF": "LPF",
          "RQ": "RQ", "RS": "RS", "MP3": "MP3"}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def values(rows: list[dict[str, str]], key: str) -> np.ndarray:
    result = []
    for row in rows:
        try:
            value = float(row.get(key, ""))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            result.append(value)
    return np.asarray(result, dtype=float)


def metric_by_attack(rows: list[dict[str, str]], suffix: str):
    names, means, stds = [], [], []
    for attack in ATTACKS:
        data = values(rows, f"{attack}_{suffix}")
        if len(data):
            names.append(LABELS[attack])
            means.append(float(np.mean(data)))
            stds.append(float(np.std(data)))
    return names, means, stds


def bar_chart(names, means, stds, title: str, ylabel: str, output: Path, color: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=stds, capsize=4, color=color, alpha=0.85)
    ax.set_xticks(x, names)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def write_summary(rows: list[dict[str, str]], output: Path) -> None:
    lines = ["# 批量结果可视化摘要", "", f"- 实验组数：{len(rows)}", ""]
    for suffix, title in [("ncc", "恢复语音 NCC"), ("odg", "载体 ODG"), ("pesq", "恢复语音 PESQ")]:
        lines.extend([f"## {title}", "", "| 攻击 | 平均值 | 标准差 | 有效样本数 |", "|---|---:|---:|---:|"])
        for attack in ATTACKS:
            data = values(rows, f"{attack}_{suffix}")
            if len(data):
                lines.append(f"| {LABELS[attack]} | {np.mean(data):.4f} | {np.std(data):.4f} | {len(data)} |")
        lines.append("")
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成批量水印实验的可视化分析结果")
    parser.add_argument("--input", type=Path, default=Path("result/batch_results/results.csv"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"找不到批量结果：{args.input}")
    output = args.out or args.input.parent / "plots"
    output.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.input)
    if not rows:
        raise ValueError("批量结果为空")

    names, means, stds = metric_by_attack(rows, "ncc")
    bar_chart(names, means, stds, "攻击后恢复语音 NCC", "NCC", output / "ncc_by_attack.png", "#4C78A8")
    names, means, stds = metric_by_attack(rows, "odg")
    bar_chart(names, means, stds, "攻击后载体 ODG", "ODG", output / "odg_by_attack.png", "#F58518")
    names, means, stds = metric_by_attack(rows, "pesq")
    if names:
        bar_chart(names, means, stds, "攻击后恢复语音 PESQ", "PESQ", output / "pesq_by_attack.png", "#54A24B")

    cover_snr = values(rows, "cover_snr_db")
    no_attack_ncc = values(rows, "NoAttack_ncc")
    count = min(len(cover_snr), len(no_attack_ncc))
    if count:
        fig, ax = plt.subplots(figsize=(7, 5.2))
        ax.scatter(cover_snr[:count], no_attack_ncc[:count], alpha=0.7, edgecolors="none")
        ax.set_xlabel("载体 SNR (dB)")
        ax.set_ylabel("无攻击恢复 NCC")
        ax.set_title("载体不可感知性与恢复质量")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output / "snr_ncc_scatter.png", dpi=180)
        plt.close(fig)
    write_summary(rows, output)
    print(f"已生成可视化结果：{output}")


if __name__ == "__main__":
    main()
