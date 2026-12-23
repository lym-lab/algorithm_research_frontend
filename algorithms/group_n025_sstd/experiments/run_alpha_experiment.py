
from pathlib import Path
import sys
from time import perf_counter

# 项目根目录
ROOT = Path(__file__).resolve().parents[1]

# 确保可以导入src中的模块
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
from src.metrics import evaluate
from src.encryption import encrypt
from src.secret_sharing import split_secret


# =====================================
# 1. 创建结果目录
# =====================================

output_dir = ROOT / "results" / "alpha_experiment"

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================
# 2. 固定实验参数
# =====================================

alpha_values = [
    0.1, 0.5, 1.0,
    1.5, 2.0, 2.5, 3.0
]

k = 2
n = 4

key1 = 173
key2 = 91
seed = 42


# =====================================
# 3. 读取原始音频
# =====================================

audio, sample_rate = sf.read(
    ROOT / "data" / "audio"
    / "test_audio.wav"
)


# =====================================
# 4. 读取原始水印
# =====================================

watermark = np.array(
    Image.open(
        ROOT / "data" / "watermarks"
        / "cameraman_64.png"
    ).convert("L")
)


# =====================================
# 5. 生成参考秘密共享份额
# =====================================

encrypted = encrypt(
    watermark,
    key1,
    key2
)

original_shares = split_secret(
    encrypted,
    k=k,
    n=n,
    seed=seed
)


# =====================================
# 6. 开始控制变量实验
# =====================================

records = []
recovered_images = []

print("=" * 65)
print("SS-TD 不同嵌入强度控制变量实验")
print("=" * 65)

print("音频时长：", len(audio) / sample_rate)
print("水印尺寸：", watermark.shape)
print("秘密共享门限：", (k, n))
print("Alpha实验列表：", alpha_values)


for alpha in alpha_values:

    print("\n" + "-" * 65)
    print(f"正在进行 Alpha = {alpha} 实验")

    # 6.1 水印嵌入

    start_time = perf_counter()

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

    embedding_time = (
        perf_counter() - start_time
    )

    # 6.2 检查音频峰值和削波风险

    peak = float(
        np.max(np.abs(marked))
    )

    clipped_samples = int(
        np.count_nonzero(
            (marked < -1.0)
            | (marked > 32767 / 32768)
        )
    )

    # 6.3 内存直接提取

    recovered_memory = extract_watermark(
        marked,
        metadata
    )

    memory_metrics = evaluate(
        audio,
        marked,
        watermark,
        recovered_memory,
        sample_rate
    )

    # 6.4 保存为真实PCM16 WAV

    audio_path = (
        output_dir
        / f"watermarked_alpha_{alpha}.wav"
    )

    sf.write(
        audio_path,
        marked,
        sample_rate,
        subtype="PCM_16"
    )

    # 6.5 从磁盘重新读取音频

    pcm_audio, pcm_sr = sf.read(
        audio_path
    )

    assert pcm_sr == sample_rate

    # 6.6 提取水印

    start_time = perf_counter()

    recovered_pcm, details = (
        extract_watermark(
            pcm_audio,
            metadata,
            return_details=True
        )
    )

    extraction_time = (
        perf_counter() - start_time
    )

    # 6.7 计算PCM16评价指标

    pcm_metrics = evaluate(
        audio,
        pcm_audio,
        watermark,
        recovered_pcm,
        sample_rate
    )

    # 6.8 分析四张秘密共享份额误差

    max_errors = []
    share_accuracies = []

    for i, segment in enumerate(
            metadata["segments"]):

        start = segment["start"]
        end = segment["end"]

        restored_float = extract_single_share(
            pcm_audio[start:end],
            segment,
            return_float=True
        )

        restored_integer = np.clip(
            np.rint(restored_float),
            0,
            256
        ).astype(np.uint16)

        max_error = float(
            np.max(
                np.abs(
                    restored_float
                    - original_shares[i]
                )
            )
        )

        accuracy = float(
            np.mean(
                restored_integer
                == original_shares[i]
            )
        )

        max_errors.append(max_error)
        share_accuracies.append(accuracy)

    # 6.9 保存恢复水印图片

    Image.fromarray(
        recovered_pcm
    ).save(
        output_dir
        / f"recovered_alpha_{alpha}.png"
    )

    recovered_images.append(
        recovered_pcm.copy()
    )

    # 6.10 记录实验指标

    record = {
        "Alpha": alpha,

        "Memory_SNR":
            memory_metrics["SNR"],

        "Memory_BER":
            memory_metrics["BER"],

        "Memory_NC":
            memory_metrics["NC"],

        "PCM16_SNR":
            pcm_metrics["SNR"],

        "PCM16_BER":
            pcm_metrics["BER"],

        "PCM16_NC":
            pcm_metrics["NC"],

        "PCM16_PSNR":
            pcm_metrics["PSNR"],

        "PixelAccuracy":
            pcm_metrics["PixelAccuracy"],

        "Capacity":
            pcm_metrics["Capacity"],

        "MaxShareFloatError":
            max(max_errors),

        "MeanShareAccuracy":
            np.mean(share_accuracies),

        "InvalidPixels":
            details["invalid_pixel_count"],

        "PeakAmplitude": peak,

        "ClippedSamples":
            clipped_samples,

        "EmbeddingTime":
            embedding_time,

        "ExtractionTime":
            extraction_time,

        "ExactRecovery": bool(
            np.array_equal(
                watermark,
                recovered_pcm
            )
        )
    }

    records.append(record)

    print(
        "PCM16 SNR:",
        round(pcm_metrics["SNR"], 6),
        "dB"
    )

    print(
        "PCM16 BER:",
        pcm_metrics["BER"]
    )

    print(
        "PCM16 NC:",
        pcm_metrics["NC"]
    )

    print(
        "份额最大浮点误差:",
        max(max_errors)
    )

    print(
        "削波采样点数:",
        clipped_samples
    )

    print(
        "精确恢复:",
        record["ExactRecovery"]
    )


# =====================================
# 7. 保存全部实验数据
# =====================================

df = pd.DataFrame(records)

df.to_csv(
    output_dir / "alpha_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("Alpha参数实验结果汇总")
print("=" * 65)

print(
    df[[
        "Alpha",
        "PCM16_SNR",
        "PCM16_BER",
        "PCM16_NC",
        "MaxShareFloatError",
        "ClippedSamples",
        "ExactRecovery"
    ]].to_string(index=False)
)


# =====================================
# 8. 绘制SNR、BER、NC和误差折线图
# =====================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9)
)

# Alpha与SNR

axes[0, 0].plot(
    df["Alpha"],
    df["PCM16_SNR"],
    marker="o",
    label="PCM16 WAV"
)

axes[0, 0].axhline(
    20,
    linestyle="--",
    label="20 dB Reference"
)

axes[0, 0].set_title(
    "Embedding Strength vs SNR"
)

axes[0, 0].set_xlabel("Alpha")
axes[0, 0].set_ylabel("SNR (dB)")
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)


# Alpha与BER

axes[0, 1].plot(
    df["Alpha"],
    df["PCM16_BER"],
    marker="o"
)

axes[0, 1].set_title(
    "Embedding Strength vs BER"
)

axes[0, 1].set_xlabel("Alpha")
axes[0, 1].set_ylabel("BER")
axes[0, 1].grid(alpha=0.3)


# Alpha与NC

axes[1, 0].plot(
    df["Alpha"],
    df["PCM16_NC"],
    marker="o"
)

axes[1, 0].set_title(
    "Embedding Strength vs NC"
)

axes[1, 0].set_xlabel("Alpha")
axes[1, 0].set_ylabel("NC")
axes[1, 0].grid(alpha=0.3)


# Alpha与份额恢复误差

axes[1, 1].plot(
    df["Alpha"],
    np.maximum(
        df["MaxShareFloatError"],
        1e-16
    ),
    marker="o"
)

axes[1, 1].axhline(
    0.5,
    linestyle="--",
    label="0.5 Reference"
)

axes[1, 1].set_yscale("log")

axes[1, 1].set_title(
    "Embedding Strength vs Share Error"
)

axes[1, 1].set_xlabel("Alpha")
axes[1, 1].set_ylabel("Maximum Float Error")
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    output_dir / "alpha_metrics.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 9. 绘制不同Alpha恢复水印对比
# =====================================

fig, axes = plt.subplots(
    2, 4,
    figsize=(14, 7)
)

all_images = [
    watermark,
    *recovered_images
]

all_titles = [
    "Original",
    *[
        f"Alpha = {alpha}"
        for alpha in alpha_values
    ]
]

for ax, image, title in zip(
        axes.ravel(),
        all_images,
        all_titles):

    ax.imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    ax.set_title(title)
    ax.axis("off")

fig.tight_layout()

fig.savefig(
    output_dir / "alpha_watermark_comparison.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 10. 筛选满足实验目标的Alpha
# =====================================

qualified = df[
    (df["PCM16_SNR"] >= 20)
    & (df["PCM16_BER"] == 0)
    & (df["ExactRecovery"])
    & (df["ClippedSamples"] == 0)
]

print("\n满足以下条件的Alpha：")

print("1. SNR >= 20 dB")
print("2. BER = 0")
print("3. 水印完全恢复")
print("4. 音频无削波")

if len(qualified) > 0:

    print(
        qualified[[
            "Alpha",
            "PCM16_SNR",
            "PCM16_BER",
            "PCM16_NC"
        ]].to_string(index=False)
    )

    best = qualified.loc[
        qualified["PCM16_SNR"].idxmax()
    ]

    print(
        "\n当前无攻击实验中SNR最高的合格Alpha：",
        best["Alpha"]
    )

else:

    print("当前参数中没有全部满足条件的Alpha")


print("\n全部Alpha参数实验运行完成！")
print("结果保存位置：", output_dir)

plt.show()
