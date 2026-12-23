
from pathlib import Path
from time import perf_counter
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from PIL import Image

from src.extraction import extract_watermark
from src.metadata import load_metadata
from src.metrics import evaluate, snr

from src.attacks import (
    gaussian_noise,
    lowpass_filter,
    compression_attack,
    match_length
)


# =====================================
# 1. 实验路径
# =====================================

input_dir = (
    ROOT / "data" / "audio"
    / "sqam_processed" / "10s_raw"
)

alpha_dir = (
    ROOT / "results"
    / "sqam_alpha_experiment"
)

output_dir = (
    ROOT / "results"
    / "sqam_alpha_robustness"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

manifest = pd.read_csv(
    ROOT / "results" / "sqam_dataset"
    / "dataset_manifest.csv"
)

manifest = manifest[
    manifest["Status"] == "Completed"
].copy()

assert len(manifest) == 20


# =====================================
# 2. 实验参数
# =====================================

alpha_values = [
    0.05, 0.1, 0.25, 0.5, 1.0
]

seed = 42

watermark = np.array(
    Image.open(
        ROOT / "data" / "watermarks"
        / "cameraman_64.png"
    ).convert("L")
)

assert watermark.shape == (64, 64)


# =====================================
# 3. 攻击条件
# =====================================

attack_cases = [
    "None",
    "Noise_30dB",
    "Noise_40dB",
    "Noise_50dB",
    "MP3_128kbps",
    "MP3_320kbps",
    "Lowpass_8000Hz"
]


def apply_attack(audio, sr, name):

    if name == "None":
        return audio.copy()

    if name == "Noise_30dB":
        return gaussian_noise(
            audio, snr_db=30, seed=seed
        )

    if name == "Noise_40dB":
        return gaussian_noise(
            audio, snr_db=40, seed=seed
        )

    if name == "Noise_50dB":
        return gaussian_noise(
            audio, snr_db=50, seed=seed
        )

    if name == "MP3_128kbps":
        return compression_attack(
            audio, sr,
            codec="mp3",
            bitrate=128
        )

    if name == "MP3_320kbps":
        return compression_attack(
            audio, sr,
            codec="mp3",
            bitrate=320
        )

    if name == "Lowpass_8000Hz":
        return lowpass_filter(
            audio, sr,
            cutoff=8000
        )

    raise ValueError("未知攻击类型")


# =====================================
# 4. 实验前检查文件是否齐全
# =====================================

for item in manifest.itertuples(index=False):

    for alpha in alpha_values:

        folder = (
            alpha_dir
            / Path(item.Audio).stem
            / f"alpha_{alpha}"
        )

        for filename in [
            "watermarked.wav",
            "metadata.npz"
        ]:

            path = folder / filename

            if not path.exists():

                raise FileNotFoundError(
                    f"缺少上一轮实验文件：{path}"
                )


# =====================================
# 5. 初始化记录
# =====================================

records = []
images = {}

case_index = 0

total_cases = (
    len(manifest)
    * len(alpha_values)
    * len(attack_cases)
)

print("=" * 70)
print("SQAM不同Alpha鲁棒性对比实验")
print("=" * 70)

print("音频数量：", len(manifest))
print("Alpha列表：", alpha_values)
print("攻击条件数量：", len(attack_cases))
print("计划实验组数：", total_cases)


# =====================================
# 6. 逐音频开展实验
# =====================================

for item in manifest.itertuples(index=False):

    filename = item.Audio
    audio_name = Path(filename).stem

    original, sr = sf.read(
        input_dir / filename,
        dtype="float64"
    )

    assert sr == 44100
    assert original.ndim == 1

    print("\n" + "=" * 70)
    print("当前音频：", filename)
    print("类别：", item.Category)

    for alpha in alpha_values:

        # 6.1 复用之前嵌入的水印音频

        folder = (
            alpha_dir
            / audio_name
            / f"alpha_{alpha}"
        )

        baseline, baseline_sr = sf.read(
            folder / "watermarked.wav",
            dtype="float64"
        )

        assert baseline_sr == sr
        assert baseline.shape == original.shape

        metadata = load_metadata(
            folder / "metadata.npz"
        )

        # 基准带水印音频的SNR

        baseline_snr = snr(
            original,
            baseline
        )

        # 6.2 验证无攻击闭环

        baseline_recovered = extract_watermark(
            baseline,
            metadata,
            selected_indices=[1, 2]
        )

        if not np.array_equal(
                watermark,
                baseline_recovered):

            raise RuntimeError(
                f"{filename}, Alpha={alpha}"
                " 无攻击基准恢复失败"
            )

        # 6.3 执行七种攻击条件

        for attack_name in attack_cases:

            case_index += 1

            print("\n" + "-" * 60)

            print(
                f"[{case_index}/{total_cases}]",
                filename,
                "Alpha =", alpha,
                attack_name
            )

            try:

                attacked_raw = apply_attack(
                    baseline,
                    sr,
                    attack_name
                )

                length_difference = (
                    len(attacked_raw)
                    - len(baseline)
                )

                attacked = match_length(
                    attacked_raw,
                    len(baseline)
                )

                if not np.all(
                        np.isfinite(attacked)):

                    raise ValueError(
                        "攻击后存在非法数值"
                    )

                # 模拟FLOAT WAV精度
                # 不额外执行PCM16量化

                attacked = attacked.astype(
                    np.float32
                ).astype(np.float64)

                # 6.4 提取水印

                start = perf_counter()

                recovered, details = (
                    extract_watermark(
                        attacked,
                        metadata,
                        selected_indices=[1, 2],
                        return_details=True
                    )
                )

                extraction_time = (
                    perf_counter() - start
                )

                # 6.5 评价指标

                metrics = evaluate(
                    original,
                    attacked,
                    watermark,
                    recovered,
                    sr
                )

                exact = bool(
                    np.array_equal(
                        watermark,
                        recovered
                    )
                )

                attack_snr = snr(
                    baseline,
                    attacked
                )

                record = {
                    "Audio": filename,
                    "Category": item.Category,
                    "Subset": item.Subset,
                    "Alpha": alpha,
                    "Attack": attack_name,

                    **metrics,

                    "BaselineSNR":
                        baseline_snr,

                    "AttackSNR":
                        attack_snr,

                    "LengthDifference":
                        length_difference,

                    "InvalidPixels":
                        details[
                            "invalid_pixel_count"
                        ],

                    "ExtractionTime":
                        extraction_time,

                    "ExactRecovery":
                        exact,

                    "Status": "Completed"
                }

                records.append(record)

                print(
                    "基准音频SNR：",
                    round(baseline_snr, 4)
                )

                print("BER：", metrics["BER"])
                print("NC：", metrics["NC"])
                print("精确恢复：", exact)

                # 仅保留代表性音频的恢复图

                if filename in [
                    "s12.wav",
                    "s49.wav",
                    "s59.wav",
                    "s64.wav"
                ]:

                    images[
                        (
                            filename,
                            alpha,
                            attack_name
                        )
                    ] = recovered.copy()

            except Exception as error:

                records.append({
                    "Audio": filename,
                    "Category": item.Category,
                    "Subset": item.Subset,
                    "Alpha": alpha,
                    "Attack": attack_name,
                    "Status": "Error",
                    "ErrorMessage": str(error)
                })

                print("实验异常：", error)

            # 每完成一组保存一次

            pd.DataFrame(records).to_csv(
                output_dir
                / "alpha_robustness_results.csv",
                index=False,
                encoding="utf-8-sig"
            )


# =====================================
# 7. 保存详细实验结果
# =====================================

df = pd.DataFrame(records)

valid = df[
    df["Status"] == "Completed"
].copy()

df[
    df["Status"] == "Error"
].to_csv(
    output_dir / "errors.csv",
    index=False,
    encoding="utf-8-sig"
)

if valid.empty:
    raise RuntimeError("没有有效实验结果")


# =====================================
# 8. 各Alpha、各攻击条件汇总
# =====================================

summary = valid.groupby(
    ["Alpha", "Attack"],
    as_index=False
).agg(
    MeanBaselineSNR=(
        "BaselineSNR", "mean"
    ),

    MeanBER=("BER", "mean"),
    StdBER=("BER", "std"),

    MeanNC=("NC", "mean"),

    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),

    ExactRecoveryCount=(
        "ExactRecovery", "sum"
    ),

    CompletedCases=("Audio", "count")
)

summary.to_csv(
    output_dir / "attack_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 9. 排除无攻击组后统计鲁棒性
# =====================================

attacks_only = valid[
    valid["Attack"] != "None"
].copy()

robustness_summary = attacks_only.groupby(
    "Alpha",
    as_index=False
).agg(
    MeanBaselineSNR=(
        "BaselineSNR", "mean"
    ),

    MeanBER=("BER", "mean"),
    MeanNC=("NC", "mean"),

    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),

    ExactRecoveryCount=(
        "ExactRecovery", "sum"
    ),

    CompletedCases=("Audio", "count")
)

robustness_summary.to_csv(
    output_dir / "robustness_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 10. 单独统计语音子集
# =====================================

subset_summary = attacks_only.groupby(
    ["Subset", "Alpha", "Attack"],
    as_index=False
).agg(
    MeanBER=("BER", "mean"),
    MeanNC=("NC", "mean"),

    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),

    CompletedCases=("Audio", "count")
)

subset_summary.to_csv(
    output_dir / "subset_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 11. 绘制不同攻击下的BER曲线
# =====================================

fig, axes = plt.subplots(
    2, 3, figsize=(16, 10)
)

for ax, attack_name in zip(
        axes.ravel(),
        attack_cases[1:]):

    part = summary[
        summary["Attack"] == attack_name
    ].sort_values("Alpha")

    ax.plot(
        part["Alpha"],
        part["MeanBER"],
        marker="o"
    )

    ax.set_title(attack_name)
    ax.set_xlabel("Alpha")
    ax.set_ylabel("Mean BER")

    ax.set_xscale("log")
    ax.set_ylim(-0.02, 0.55)

    ax.set_xticks(alpha_values)
    ax.set_xticklabels(alpha_values)

    ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    output_dir / "alpha_attack_ber.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 12. 绘制BER热力图
# =====================================

heatmap = summary.pivot_table(
    index="Attack",
    columns="Alpha",
    values="MeanBER"
)

heatmap = heatmap.reindex(
    index=attack_cases,
    columns=alpha_values
)

fig, ax = plt.subplots(
    figsize=(10, 7)
)

im = ax.imshow(
    heatmap.values,
    cmap="RdYlGn_r",
    aspect="auto",
    vmin=0,
    vmax=0.5
)

ax.set_xticks(
    range(len(alpha_values)),
    alpha_values
)

ax.set_yticks(
    range(len(attack_cases)),
    attack_cases
)

ax.set_xlabel("Alpha")
ax.set_title("Mean BER Heatmap")

for i in range(len(attack_cases)):

    for j in range(len(alpha_values)):

        value = heatmap.iloc[i, j]

        if np.isfinite(value):

            ax.text(
                j, i,
                f"{value:.4f}",
                ha="center",
                va="center",
                fontsize=10
            )

fig.colorbar(
    im, ax=ax,
    label="Mean BER"
)

fig.tight_layout()

fig.savefig(
    output_dir / "ber_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 13. 音频质量与鲁棒性权衡
# =====================================

fig, axes = plt.subplots(
    1, 3, figsize=(16, 5)
)

plots = [
    (
        "MeanBaselineSNR",
        "Baseline Audio SNR (dB)"
    ),
    (
        "MeanBER",
        "Mean BER under Attacks"
    ),
    (
        "ExactRecoveryRate",
        "Exact Recovery Rate"
    )
]

for ax, (column, title) in zip(
        axes, plots):

    ax.plot(
        robustness_summary["Alpha"],
        robustness_summary[column],
        marker="o"
    )

    ax.set_title(title)
    ax.set_xlabel("Alpha")
    ax.set_xscale("log")

    ax.set_xticks(alpha_values)
    ax.set_xticklabels(alpha_values)

    ax.grid(alpha=0.3)

axes[0].axhline(
    20,
    linestyle="--",
    label="20 dB Reference"
)

axes[0].legend()

axes[2].set_ylim(-0.02, 1.02)

fig.tight_layout()

fig.savefig(
    output_dir / "quality_robustness_tradeoff.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 14. 代表性水印恢复图
# =====================================

selected_audio = [
    "s12.wav",
    "s49.wav",
    "s59.wav",
    "s64.wav"
]

for filename in selected_audio:

    fig, axes = plt.subplots(
        len(attack_cases),
        len(alpha_values),
        figsize=(13, 17)
    )

    for i, attack_name in enumerate(
            attack_cases):

        for j, alpha in enumerate(
                alpha_values):

            ax = axes[i, j]

            image = images.get(
                (
                    filename,
                    alpha,
                    attack_name
                )
            )

            if image is not None:

                ax.imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=255
                )

            ax.set_title(
                f"{attack_name}\na={alpha}",
                fontsize=8
            )

            ax.axis("off")

    fig.tight_layout()

    fig.savefig(
        output_dir
        / f"{Path(filename).stem}_watermarks.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# =====================================
# 15. 最终输出
# =====================================

print("\n" + "=" * 70)
print("不同Alpha鲁棒性详细汇总")
print("=" * 70)

print(summary.to_string(index=False))

print("\n排除无攻击对照后的总体统计：")

print(
    robustness_summary.to_string(index=False)
)

print("\n语音及扩展音频子集统计：")

print(
    subset_summary.to_string(index=False)
)

print("\n计划实验组数：", total_cases)
print("正常完成组数：", len(valid))
print("异常组数：", total_cases - len(valid))

print(
    "无攻击精确恢复数量：",
    int(
        valid[
            valid["Attack"] == "None"
        ]["ExactRecovery"].sum()
    ),
    "/ 100"
)

print(
    "攻击条件下精确恢复数量：",
    int(attacks_only["ExactRecovery"].sum()),
    "/ 600"
)

print("结果保存位置：", output_dir)

print("不同Alpha鲁棒性实验结束！")

plt.show()
