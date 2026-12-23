
from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from PIL import Image

from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.metadata import save_metadata, load_metadata
from src.metrics import evaluate, snr

from src.gain_compensation import (
    rms,
    compensate_gain
)


# =====================================
# 1. 实验配置
# =====================================

output_dir = (
    ROOT / "results"
    / "gain_compensation_experiment"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

alpha = 1.0

k, n = 2, 4
key1, key2 = 173, 91
seed = 42

gain_values = [
    0.25, 0.5, 0.8,
    1.0, 1.2, 1.5
]

formats = ["FLOAT", "PCM_16"]


# =====================================
# 2. 读取音频和水印
# =====================================

audio, sr = sf.read(
    ROOT / "data" / "audio"
    / "test_audio.wav"
)

watermark = np.array(
    Image.open(
        ROOT / "data" / "watermarks"
        / "cameraman_64.png"
    ).convert("L")
)


# =====================================
# 3. 生成统一带水印音频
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

baseline_path = (
    output_dir / "baseline.wav"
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

key_path = (
    output_dir / "watermark_key.npz"
)

save_metadata(
    key_path,
    metadata
)

metadata = load_metadata(key_path)

baseline_recovered = extract_watermark(
    baseline,
    metadata
)

assert np.array_equal(
    watermark,
    baseline_recovered
), "无攻击基准恢复失败"


# =====================================
# 4. 保存参考RMS
# =====================================

reference_rms = rms(baseline)

rms_path = output_dir / "gain_reference.json"

with open(
        rms_path,
        "w",
        encoding="utf-8") as file:

    json.dump(
        {
            "reference_rms": reference_rms
        },
        file,
        indent=2
    )

# 从文件重新读取参考值

with open(
        rms_path,
        "r",
        encoding="utf-8") as file:

    loaded_rms = json.load(
        file
    )["reference_rms"]


print("=" * 65)
print("SS-TD 幅度缩放补偿改进实验")
print("=" * 65)

print("参考RMS：", reference_rms)
print("原始带水印音频峰值：",
      np.max(np.abs(baseline)))

print("无攻击基准恢复：通过")


# =====================================
# 5. 执行控制变量实验
# =====================================

records = []
images = {}

for audio_format in formats:

    for true_gain in gain_values:

        case_name = (
            f"{audio_format}_gain_{true_gain}"
        )

        case_dir = output_dir / case_name

        case_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        print("\n" + "-" * 65)
        print("实验组：", case_name)

        # 5.1 产生幅度缩放攻击

        attacked_raw = (
            baseline * true_gain
        )

        over_range = int(
            np.count_nonzero(
                (attacked_raw < -1.0)
                | (
                    attacked_raw
                    > 32767 / 32768
                )
            )
        )

        # 5.2 保存攻击音频

        attacked_path = (
            case_dir / "attacked.wav"
        )

        sf.write(
            attacked_path,
            attacked_raw,
            sr,
            subtype=audio_format
        )

        attacked, attacked_sr = sf.read(
            attacked_path
        )

        assert attacked_sr == sr

        # 5.3 原始方法直接提取

        original_recovered = (
            extract_watermark(
                attacked,
                metadata
            )
        )

        # 5.4 自动估计增益并补偿
        # 此处没有传入真实攻击增益

        corrected, estimated_gain = (
            compensate_gain(
                attacked,
                loaded_rms
            )
        )

        # 5.5 改进方法提取

        improved_recovered = (
            extract_watermark(
                corrected,
                metadata
            )
        )

        # 5.6 保存对比结果

        Image.fromarray(
            original_recovered
        ).save(
            case_dir
            / "recovered_baseline.png"
        )

        Image.fromarray(
            improved_recovered
        ).save(
            case_dir
            / "recovered_improved.png"
        )

        sf.write(
            case_dir / "corrected.wav",
            corrected,
            sr,
            subtype="FLOAT"
        )

        images[
            (audio_format, true_gain, "Baseline")
        ] = original_recovered.copy()

        images[
            (audio_format, true_gain, "Improved")
        ] = improved_recovered.copy()

        # 5.7 计算评价指标

        modes = [
            (
                "Baseline",
                attacked,
                original_recovered
            ),
            (
                "Improved",
                corrected,
                improved_recovered
            )
        ]

        for mode, extraction_audio, recovered in modes:

            # SNR始终使用实际存储音频计算
            # 不用补偿后音频美化播放质量

            metrics = evaluate(
                audio,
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

            wrong_bits = int(
                np.count_nonzero(
                    np.unpackbits(
                        watermark.ravel()
                    )
                    != np.unpackbits(
                        recovered.ravel()
                    )
                )
            )

            record = {
                "Format": audio_format,
                "TrueGain": true_gain,
                "EstimatedGain": estimated_gain,

                "GainError": abs(
                    estimated_gain - true_gain
                ),

                "Mode": mode,

                **metrics,

                "WrongBits": wrong_bits,

                "ExtractionSignalSNR": snr(
                    baseline,
                    extraction_audio
                ),

                "OverRangeSamples":
                    over_range,

                "PotentialClippedSamples": (
                    over_range
                    if audio_format == "PCM_16"
                    else 0
                ),

                "ExactRecovery": exact
            }

            records.append(record)

            print(
                mode,
                "BER =", metrics["BER"],
                "NC =", metrics["NC"],
                "Exact =", exact
            )

        print(
            "真实增益：", true_gain
        )

        print(
            "估计增益：", estimated_gain
        )

        print(
            "超幅采样点：", over_range
        )

        # 逐组保存数据

        pd.DataFrame(records).to_csv(
            output_dir / "gain_results.csv",
            index=False,
            encoding="utf-8-sig"
        )


# =====================================
# 6. 汇总实验结果
# =====================================

df = pd.DataFrame(records)

summary = df.groupby(
    ["Format", "Mode"],
    as_index=False
).agg(
    MeanBER=("BER", "mean"),
    MeanNC=("NC", "mean"),
    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),
    TotalCases=("TrueGain", "count")
)

summary.to_csv(
    output_dir / "gain_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("增益补偿实验结果")
print("=" * 65)

columns = [
    "Format",
    "TrueGain",
    "EstimatedGain",
    "Mode",
    "BER",
    "NC",
    "WrongBits",
    "PotentialClippedSamples",
    "ExactRecovery"
]

print(
    df[columns].to_string(index=False)
)

print("\n分类汇总：")
print(summary.to_string(index=False))


# =====================================
# 7. 绘制BER与NC对比曲线
# =====================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9)
)

for row, audio_format in enumerate(formats):

    for mode in ["Baseline", "Improved"]:

        subset = df[
            (df["Format"] == audio_format)
            & (df["Mode"] == mode)
        ].sort_values("TrueGain")

        axes[row, 0].plot(
            subset["TrueGain"],
            subset["BER"],
            marker="o",
            label=mode
        )

        axes[row, 1].plot(
            subset["TrueGain"],
            subset["NC"],
            marker="s",
            label=mode
        )

    axes[row, 0].set_title(
        f"{audio_format}: BER"
    )

    axes[row, 1].set_title(
        f"{audio_format}: NC"
    )

    for ax in axes[row]:

        ax.set_xlabel("True Gain")
        ax.set_xticks(gain_values)
        ax.legend()
        ax.grid(alpha=0.3)

axes[0, 0].set_ylabel("BER")
axes[1, 0].set_ylabel("BER")

axes[0, 1].set_ylabel("NC")
axes[1, 1].set_ylabel("NC")

fig.tight_layout()

fig.savefig(
    output_dir / "gain_metrics.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 8. 绘制PCM16水印恢复对比
# =====================================

fig, axes = plt.subplots(
    2, len(gain_values),
    figsize=(17, 6)
)

for i, gain in enumerate(gain_values):

    for row, mode in enumerate(
            ["Baseline", "Improved"]):

        image = images[
            ("PCM_16", gain, mode)
        ]

        axes[row, i].imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[row, i].set_title(
            f"{mode}\nGain={gain}"
        )

        axes[row, i].axis("off")

fig.tight_layout()

fig.savefig(
    output_dir / "gain_watermarks.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 9. 绘制增益估计误差
# =====================================

fig, ax = plt.subplots(
    figsize=(7, 6)
)

for audio_format in formats:

    subset = df[
        (df["Format"] == audio_format)
        & (df["Mode"] == "Improved")
    ].sort_values("TrueGain")

    ax.plot(
        subset["TrueGain"],
        subset["EstimatedGain"],
        marker="o",
        label=audio_format
    )

ax.plot(
    gain_values,
    gain_values,
    linestyle="--",
    label="Ideal Estimation"
)

ax.set_xlabel("True Gain")
ax.set_ylabel("Estimated Gain")
ax.set_title("Gain Estimation Accuracy")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    output_dir / "gain_estimation.png",
    dpi=300,
    bbox_inches="tight"
)

print("\n增益补偿实验全部运行完成！")
print("实验记录数量：", len(df))
print("结果保存位置：", output_dir)

plt.show()
