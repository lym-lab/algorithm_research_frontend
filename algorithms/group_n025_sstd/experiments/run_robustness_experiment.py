
from pathlib import Path
import sys
from time import perf_counter
from itertools import combinations

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from PIL import Image

from src.embedding import embed_watermark

from src.extraction import (
    extract_watermark,
    extract_single_share
)

from src.encryption import encrypt
from src.secret_sharing import split_secret
from src.metadata import save_metadata, load_metadata
from src.metrics import evaluate, snr, ber

from src.attacks import (
    gaussian_noise,
    lowpass_filter,
    resampling_attack,
    echo_attack,
    amplitude_scaling,
    compression_attack,
    repeated_compression,
    match_length
)


# =====================================
# 1. 实验路径与参数
# =====================================

output_dir = (
    ROOT / "results" / "robustness_experiment"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

alpha = 1.0

k, n = 2, 4
key1, key2 = 173, 91
seed = 42


# =====================================
# 2. 读取音频与水印
# =====================================

audio, sr = sf.read(
    ROOT / "data" / "audio" / "test_audio.wav"
)

watermark = np.array(
    Image.open(
        ROOT / "data" / "watermarks"
        / "cameraman_64.png"
    ).convert("L")
)

original_shares = split_secret(
    encrypt(watermark, key1, key2),
    k=k,
    n=n,
    seed=seed
)


# =====================================
# 3. 生成统一的带水印音频
# =====================================

marked, metadata = embed_watermark(
    audio,
    watermark,
    alpha=alpha,
    k=k,
    n=n,
    key1=key1,
    key2=key2,
    seed=seed
)

# 保存实际PCM16带水印文件
baseline_path = (
    output_dir / "watermarked_baseline.wav"
)

sf.write(
    baseline_path,
    marked,
    sr,
    subtype="PCM_16"
)

baseline, baseline_sr = sf.read(
    baseline_path
)

assert baseline_sr == sr

key_path = output_dir / "watermark_key.npz"

save_metadata(key_path, metadata)
metadata = load_metadata(key_path)

# 无攻击闭环验证
baseline_recovered = extract_watermark(
    baseline,
    metadata
)

assert np.array_equal(
    watermark,
    baseline_recovered
), "无攻击基准恢复失败，请先检查核心算法"

Image.fromarray(watermark).save(
    output_dir / "original_watermark.png"
)

print("=" * 65)
print("SS-TD 音频水印鲁棒性实验")
print("=" * 65)

print("采样率：", sr)
print("音频时长：", len(audio) / sr)
print("水印尺寸：", watermark.shape)
print("Alpha：", alpha)
print("门限：", (k, n))
print("无攻击基准验证：通过")


# =====================================
# 4. 构建全部攻击实验组
# =====================================

cases = [
    (
        "None",
        0,
        "no_attack",
        lambda: baseline.copy()
    )
]


# 高斯白噪声
for value in [20, 30, 40, 50]:

    cases.append((
        "Noise",
        value,
        f"noise_{value}dB",
        lambda v=value: gaussian_noise(
            baseline,
            snr_db=v,
            seed=seed
        )
    ))


# 低通滤波
for value in [4000, 8000, 12000, 16000]:

    cases.append((
        "Lowpass",
        value,
        f"lowpass_{value}Hz",
        lambda v=value: lowpass_filter(
            baseline,
            sr,
            cutoff=v
        )
    ))


# 重采样
for value in [16000, 22050, 32000]:

    cases.append((
        "Resampling",
        value,
        f"resampling_{value}Hz",
        lambda v=value: resampling_attack(
            baseline,
            sr,
            target_sr=v
        )
    ))


# 回声，固定衰减系数0.3
for value in [50, 100, 200]:

    cases.append((
        "Echo",
        value,
        f"echo_{value}ms",
        lambda v=value: echo_attack(
            baseline,
            sr,
            delay_ms=v,
            decay=0.3
        )
    ))


# 幅度缩放
for value in [0.5, 0.8, 1.2]:

    cases.append((
        "Gain",
        value,
        f"gain_{value}",
        lambda v=value: amplitude_scaling(
            baseline,
            gain=v
        )
    ))


# MP3压缩
for value in [64, 128, 192, 320]:

    cases.append((
        "MP3",
        value,
        f"mp3_{value}kbps",
        lambda v=value: compression_attack(
            baseline,
            sr,
            codec="mp3",
            bitrate=v
        )
    ))


# AAC压缩
for value in [64, 128, 192, 256]:

    cases.append((
        "AAC",
        value,
        f"aac_{value}kbps",
        lambda v=value: compression_attack(
            baseline,
            sr,
            codec="aac",
            bitrate=v
        )
    ))


# 多次MP3压缩
for value in [1, 2, 3, 5]:

    cases.append((
        "RepeatedMP3",
        value,
        f"repeated_mp3_{value}",
        lambda v=value: repeated_compression(
            baseline,
            sr,
            codec="mp3",
            bitrate=128,
            times=v
        )
    ))


# =====================================
# 5. 执行全部鲁棒性实验
# =====================================

records = []
combination_records = []
recovered_images = {}

total = len(cases)

print("实验总组数：", total)

for index, (
        attack_type,
        parameter,
        case_name,
        attack_function
) in enumerate(cases, start=1):

    print("\n" + "-" * 65)

    print(
        f"[{index}/{total}]",
        case_name
    )

    case_dir = output_dir / case_name

    case_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        # -----------------------------
        # 5.1 执行攻击
        # -----------------------------

        attacked_raw = attack_function()

        length_difference = (
            len(attacked_raw) - len(baseline)
        )

        attacked = match_length(
            attacked_raw,
            len(baseline)
        )

        if not np.all(np.isfinite(attacked)):
            raise ValueError("攻击音频存在非法数值")

        # 不额外执行削波或归一化
        # 保留单一攻击因素
        sf.write(
            case_dir / "attacked.wav",
            attacked,
            sr,
            subtype="FLOAT"
        )

        # 从保存后的攻击音频重新提取
        attacked, attacked_sr = sf.read(
            case_dir / "attacked.wav"
        )

        assert attacked_sr == sr

        # -----------------------------
        # 5.2 提取水印
        # -----------------------------

        start_time = perf_counter()

        recovered, details = extract_watermark(
            attacked,
            metadata,
            selected_indices=[1, 2],
            return_details=True
        )

        extraction_time = (
            perf_counter() - start_time
        )

        # -----------------------------
        # 5.3 计算评价指标
        # -----------------------------

        metrics = evaluate(
            audio,
            attacked,
            watermark,
            recovered,
            sr
        )

        # 攻击自身引入的失真
        attack_snr = snr(
            baseline,
            attacked
        )

        exact = bool(
            np.array_equal(
                watermark,
                recovered
            )
        )

        wrong_bits = int(
            np.count_nonzero(
                np.unpackbits(watermark.ravel())
                != np.unpackbits(recovered.ravel())
            )
        )

        # -----------------------------
        # 5.4 分析各秘密份额恢复误差
        # -----------------------------

        share_errors = []
        share_accuracies = []
        exact_shares = 0

        for i, segment in enumerate(
                metadata["segments"]):

            left = segment["start"]
            right = segment["end"]

            restored_float = extract_single_share(
                attacked[left:right],
                segment,
                return_float=True
            )

            restored_int = np.clip(
                np.rint(restored_float),
                0,
                256
            ).astype(np.uint16)

            error = np.abs(
                restored_float
                - original_shares[i]
            )

            share_errors.append(
                float(np.max(error))
            )

            share_accuracies.append(
                float(np.mean(
                    restored_int
                    == original_shares[i]
                ))
            )

            if np.array_equal(
                    restored_int,
                    original_shares[i]):

                exact_shares += 1

        # -----------------------------
        # 5.5 验证全部合法份额组合
        # -----------------------------

        successful_pairs = 0

        for indices in combinations(
                range(1, n + 1), k):

            pair_recovered, pair_details = (
                extract_watermark(
                    attacked,
                    metadata,
                    selected_indices=list(indices),
                    return_details=True
                )
            )

            pair_success = bool(
                np.array_equal(
                    watermark,
                    pair_recovered
                )
            )

            if pair_success:
                successful_pairs += 1

            combination_records.append({
                "Case": case_name,
                "Indices": str(indices),
                "BER": ber(
                    watermark,
                    pair_recovered
                ),
                "ExactRecovery": pair_success,
                "InvalidPixels": pair_details[
                    "invalid_pixel_count"
                ]
            })

        # -----------------------------
        # 5.6 保存恢复水印
        # -----------------------------

        Image.fromarray(recovered).save(
            case_dir / "recovered.png"
        )

        recovered_images[case_name] = (
            recovered.copy()
        )

        # -----------------------------
        # 5.7 记录实验数据
        # -----------------------------

        record = {
            "Attack": attack_type,
            "Parameter": parameter,
            "Case": case_name,
            "Status": "Completed",

            **metrics,

            "AttackSNR": attack_snr,

            "WrongBits": wrong_bits,

            "MaxShareError":
                max(share_errors),

            "MeanShareAccuracy":
                np.mean(share_accuracies),

            "ExactShares": exact_shares,

            "SuccessfulPairs":
                successful_pairs,

            "TotalPairs": 6,

            "InvalidPixels":
                details["invalid_pixel_count"],

            "LengthDifference":
                length_difference,

            "PeakAmplitude": float(
                np.max(np.abs(attacked))
            ),

            "OverRangeSamples": int(
                np.count_nonzero(
                    np.abs(attacked) > 1
                )
            ),

            "ExtractionTime":
                extraction_time,

            "ExactRecovery": exact
        }

        records.append(record)

        print("SNR：", round(metrics["SNR"], 6))
        print("攻击SNR：", attack_snr)
        print("BER：", metrics["BER"])
        print("NC：", metrics["NC"])
        print("错误比特：", wrong_bits)
        print("最大份额误差：", max(share_errors))
        print("精确恢复份额数：", exact_shares)
        print("成功份额组合：", successful_pairs, "/ 6")
        print("长度变化：", length_difference)
        print("精确恢复：", exact)

    except Exception as error:

        print("本组实验运行异常：", error)

        records.append({
            "Attack": attack_type,
            "Parameter": parameter,
            "Case": case_name,
            "Status": "Error",
            "ErrorMessage": str(error)
        })

    # 每完成一组就保存，避免中途丢失数据
    pd.DataFrame(records).to_csv(
        output_dir / "robustness_results.csv",
        index=False,
        encoding="utf-8-sig"
    )


# =====================================
# 6. 汇总所有实验结果
# =====================================

df = pd.DataFrame(records)

pd.DataFrame(combination_records).to_csv(
    output_dir / "robustness_pairs.csv",
    index=False,
    encoding="utf-8-sig"
)

valid = df[
    df["Status"] == "Completed"
].copy()

if valid.empty:
    raise RuntimeError("没有成功运行的实验组")

columns = [
    "Case",
    "SNR",
    "AttackSNR",
    "BER",
    "NC",
    "MaxShareError",
    "ExactShares",
    "SuccessfulPairs",
    "ExactRecovery"
]

print("\n" + "=" * 65)
print("鲁棒性实验结果汇总")
print("=" * 65)

print(
    valid[columns].to_string(index=False)
)


# =====================================
# 7. 按攻击类型汇总性能
# =====================================

summary = valid.groupby(
    "Attack",
    as_index=False
).agg(
    MeanBER=("BER", "mean"),
    MeanNC=("NC", "mean"),
    MeanSNR=("SNR", "mean"),
    ExactRecoveryRate=("ExactRecovery", "mean"),
    MeanSuccessfulPairs=("SuccessfulPairs", "mean"),
    CompletedCases=("Case", "count")
)

summary.to_csv(
    output_dir / "robustness_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 8. 绘制各类攻击的BER与NC曲线
# =====================================

attack_types = [
    ("Noise", "Noise SNR (dB)"),
    ("Lowpass", "Cutoff (Hz)"),
    ("Resampling", "Sample Rate (Hz)"),
    ("Echo", "Delay (ms)"),
    ("Gain", "Gain"),
    ("MP3", "Bitrate (kbps)"),
    ("AAC", "Bitrate (kbps)"),
    ("RepeatedMP3", "Compression Rounds")
]

fig, axes = plt.subplots(
    4, 2, figsize=(14, 15)
)

for ax, (attack_type, xlabel) in zip(
        axes.ravel(),
        attack_types):

    subset = valid[
        valid["Attack"] == attack_type
    ].sort_values("Parameter")

    if subset.empty:
        ax.set_title(f"{attack_type}: No results")
        continue

    ax.plot(
        subset["Parameter"],
        subset["BER"],
        marker="o",
        color="tab:blue",
        label="BER"
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("BER", color="tab:blue")
    ax.set_ylim(-0.02, 1.02)

    ax.set_title(attack_type)
    ax.grid(alpha=0.3)

    second_ax = ax.twinx()

    second_ax.plot(
        subset["Parameter"],
        subset["NC"],
        marker="s",
        linestyle="--",
        color="tab:orange",
        label="NC"
    )

    second_ax.set_ylabel(
        "NC", color="tab:orange"
    )

    second_ax.set_ylim(-0.02, 1.02)

fig.tight_layout()

fig.savefig(
    output_dir / "robustness_metrics.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 9. 绘制典型恢复图像对比
# =====================================

selected_cases = [
    "no_attack",
    "noise_20dB",
    "noise_40dB",
    "lowpass_8000Hz",
    "lowpass_16000Hz",
    "resampling_22050Hz",
    "echo_100ms",
    "gain_0.8",
    "mp3_64kbps",
    "mp3_128kbps",
    "mp3_320kbps",
    "aac_128kbps",
    "aac_256kbps",
    "repeated_mp3_3",
    "repeated_mp3_5"
]

fig, axes = plt.subplots(
    4, 4, figsize=(15, 15)
)

axes[0, 0].imshow(
    watermark,
    cmap="gray",
    vmin=0,
    vmax=255
)

axes[0, 0].set_title("Original")
axes[0, 0].axis("off")

for ax, name in zip(
        axes.ravel()[1:],
        selected_cases):

    if name in recovered_images:

        image = recovered_images[name]

        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        row = valid[
            valid["Case"] == name
        ].iloc[0]

        ax.set_title(
            f"{name}\nBER={row['BER']:.4f}",
            fontsize=10
        )

    else:

        ax.set_title(name)

        ax.text(
            0.5, 0.5,
            "No Result",
            ha="center",
            va="center",
            transform=ax.transAxes
        )

    ax.axis("off")

fig.tight_layout()

fig.savefig(
    output_dir / "robustness_watermarks.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 10. 绘制多次MP3压缩结果
# =====================================

repeated = valid[
    valid["Attack"] == "RepeatedMP3"
].sort_values("Parameter")

if not repeated.empty:

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4)
    )

    for ax, column, title in zip(
            axes,
            ["BER", "NC", "MaxShareError"],
            [
                "Bit Error Rate",
                "Normalized Correlation",
                "Maximum Share Error"
            ]):

        ax.plot(
            repeated["Parameter"],
            repeated[column],
            marker="o"
        )

        ax.set_title(title)
        ax.set_xlabel("Compression Rounds")
        ax.set_xticks([1, 2, 3, 5])
        ax.grid(alpha=0.3)

    axes[2].axhline(
        0.5,
        linestyle="--",
        label="0.5 Reference"
    )

    axes[2].legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "repeated_compression.png",
        dpi=300,
        bbox_inches="tight"
    )


# =====================================
# 11. 输出最终实验总结
# =====================================

print("\n" + "=" * 65)
print("各攻击类型性能汇总")
print("=" * 65)

print(summary.to_string(index=False))

print("\n计划实验组数：", total)
print("正常运行组数：", len(valid))

print(
    "运行异常组数：",
    total - len(valid)
)

print(
    "精确恢复组数：",
    int(valid["ExactRecovery"].sum())
)

print("鲁棒性实验运行结束！")
print("结果保存位置：", output_dir)

plt.show()
