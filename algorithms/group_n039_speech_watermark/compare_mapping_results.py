"""绘制不同选帧映射方法的批量实验对比柱状图。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


def configure_chinese_font() -> None:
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

METHODS = {
    "Logistic": Path("result/batch_results/results.json"),
    "Tent Map": Path("result/batch_results_tent/results.json"),
    "Sine Map": Path("result/batch_results_sine/results.json"),
    "固定种子随机": Path("result/batch_results_random/results.json"),
}
COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
ATTACKS = ["NoAttack", "AS", "AWGN", "LPF", "RQ", "RS", "MP3"]
ATTACK_LABELS = {
    "NoAttack": "无攻击", "AS": "AS", "AWGN": "AWGN", "LPF": "LPF",
    "RQ": "RQ", "RS": "RS", "MP3": "MP3",
}


def load_results(root: Path) -> dict[str, dict[str, float]]:
    result = {}
    for name, relative_path in METHODS.items():
        path = root / relative_path
        if not path.exists():
            raise FileNotFoundError(f"找不到结果文件：{path}")
        report = json.loads(path.read_text(encoding="utf-8"))
        result[name] = report["mean"]
    return result


def grouped_bars(ax, data, keys, title, ylabel):
    method_names = list(data)
    x = np.arange(len(keys))
    width = 0.8 / len(method_names)
    for index, (method, color) in enumerate(zip(method_names, COLORS)):
        values = [data[method].get(key, np.nan) for key in keys]
        ax.bar(x + (index - (len(method_names) - 1) / 2) * width,
               values, width, label=method, color=color)
    ax.set_xticks(x, [ATTACK_LABELS.get(key, key) for key in keys])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)


def write_summary(data: dict[str, dict[str, float]], output: Path) -> None:
    rows = [
        ("无攻击 NCC", "NoAttack_ncc", ".6f"),
        ("AWGN NCC", "AWGN_ncc", ".6f"),
        ("RS NCC", "RS_ncc", ".6f"),
        ("平均 ODG", "NoAttack_odg", ".4f"),
        ("平均 PESQ", "NoAttack_pesq", ".4f"),
        ("载体 SNR（dB）", "cover_snr_db", ".4f"),
    ]
    lines = ["# 不同选帧映射方法对比", "", "所有数值为 150 组批量实验的平均值。", "",
             "| 指标 | " + " | ".join(data) + " |", "|---|" + "---:|" * len(data)]
    for label, key, fmt in rows:
        values = [format(data[name].get(key, float("nan")), fmt) for name in data]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="对比 Logistic、Tent、Sine 和随机选帧方法")
    parser.add_argument("--root", type=Path, default=Path("."), help="项目根目录")
    parser.add_argument("--out", type=Path, default=Path("result/mapping_comparison"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_results(args.root)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    grouped_bars(axes[0, 0], data, [f"{attack}_ncc" for attack in ATTACKS],
                 "不同选帧方法的 NCC 对比", "NCC")
    axes[0, 0].set_xticks(np.arange(len(ATTACKS)), [ATTACK_LABELS[a] for a in ATTACKS])
    grouped_bars(axes[0, 1], data, [f"{attack}_odg" for attack in ATTACKS],
                 "不同选帧方法的 ODG 对比", "ODG")
    axes[0, 1].set_xticks(np.arange(len(ATTACKS)), [ATTACK_LABELS[a] for a in ATTACKS])
    grouped_bars(axes[1, 0], data, [f"{attack}_pesq" for attack in ATTACKS],
                 "不同选帧方法的 PESQ 对比", "PESQ")
    axes[1, 0].set_xticks(np.arange(len(ATTACKS)), [ATTACK_LABELS[a] for a in ATTACKS])
    grouped_bars(axes[1, 1], data, ["cover_snr_db"],
                 "不同选帧方法的载体质量对比", "SNR（dB）")
    axes[1, 1].set_xticks([0], ["载体 SNR"])
    axes[0, 0].legend(loc="lower left", fontsize=9)
    fig.suptitle("语音水印不同选帧映射方法实验对比", fontsize=16)
    fig.tight_layout()
    fig.savefig(args.out / "mapping_metrics_comparison.png", dpi=200)
    plt.close(fig)
    write_summary(data, args.out)
    print(f"已生成：{args.out / 'mapping_metrics_comparison.png'}")
    print(f"已生成：{args.out / 'summary.md'}")


if __name__ == "__main__":
    main()
