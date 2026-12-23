
from pathlib import Path
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from PIL import Image

from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.extraction import extract_single_share
from src.metadata import (
    save_metadata,
    load_metadata
)
from src.metrics import evaluate
from src.encryption import encrypt
from src.secret_sharing import split_secret


# =====================================
# 1. 项目路径
# =====================================

root = Path(__file__).resolve().parent

output_dir = root / "results" / "watermark"

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================
# 2. 实验参数
# =====================================

alpha = 1.0

k = 2
n = 4

key1 = 173
key2 = 91

seed = 42


# =====================================
# 3. 读取原始音频
# =====================================

audio, sample_rate = sf.read(
    root / "data" / "audio"
    / "test_audio.wav"
)


# =====================================
# 4. 读取原始水印
# =====================================

watermark = np.array(
    Image.open(
        root / "data" / "watermarks"
        / "cameraman_64.png"
    ).convert("L")
)


print("=" * 60)
print("SS-TD 完整音频水印闭环实验")
print("=" * 60)

print("音频采样率：", sample_rate)

print(
    "音频时长：",
    len(audio) / sample_rate,
    "秒"
)

print("音频采样点数：", len(audio))
print("水印尺寸：", watermark.shape)
print("嵌入强度：", alpha)
print("秘密共享门限：", (k, n))


# =====================================
# 5. 完整水印嵌入
# =====================================

start_time = perf_counter()

watermarked_audio, metadata = embed_watermark(
    audio,
    watermark,
    alpha=alpha,
    k=k,
    n=n,
    key1=key1,
    key2=key2,
    seed=seed
)

embedding_time = perf_counter() - start_time

print("\n完整水印嵌入成功！")

print(
    "嵌入运行时间：",
    round(embedding_time, 4),
    "秒"
)

for segment in metadata["segments"]:

    print(
        f"份额{segment['share_index']}：",
        f"奇异值数量={segment['rows']}",
        f"有效采样点={segment['used_length']}"
    )

total_singular_values = sum(
    s["rows"]
    for s in metadata["segments"]
)

print(
    "总嵌入奇异值数量：",
    total_singular_values
)


# =====================================
# 6. 内存中直接提取水印
# =====================================

start_time = perf_counter()

recovered_memory, memory_details = (
    extract_watermark(
        watermarked_audio,
        metadata,
        return_details=True
    )
)

extraction_time = perf_counter() - start_time

memory_success = np.array_equal(
    watermark,
    recovered_memory
)

print(
    "\n内存直接提取成功：",
    memory_success
)

print(
    "提取运行时间：",
    round(extraction_time, 4),
    "秒"
)


# =====================================
# 7. 验证全部合法份额组合
# =====================================

print("\n全部合法份额组合验证：")

combination_records = []

for indices in combinations(
        range(1, n + 1), k):

    recovered = extract_watermark(
        watermarked_audio,
        metadata,
        selected_indices=list(indices)
    )

    success = np.array_equal(
        watermark,
        recovered
    )

    print(
        f"份额 {list(indices)}：",
        success
    )

    combination_records.append({
        "Indices": str(list(indices)),
        "Success": success
    })

all_combinations_success = all(
    record["Success"]
    for record in combination_records
)

pd.DataFrame(
    combination_records
).to_csv(
    output_dir / "combination_results.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 8. 保存辅助参数
# =====================================

key_path = (
    output_dir / "watermark_key.npz"
)

save_metadata(
    key_path,
    metadata
)

key_size = key_path.stat().st_size

print(
    "\n辅助参数文件大小：",
    key_size,
    "bytes"
)


# =====================================
# 9. 保存原始音频和带水印音频
# =====================================

sf.write(
    output_dir / "original.wav",
    audio,
    sample_rate,
    subtype="PCM_16"
)

float_path = (
    output_dir / "watermarked_float.wav"
)

pcm_path = (
    output_dir / "watermarked_pcm16.wav"
)

peak = float(
    np.max(np.abs(watermarked_audio))
)

clipped_samples = int(
    np.count_nonzero(
        (watermarked_audio < -1.0)
        | (watermarked_audio > 32767 / 32768)
    )
)

print("带水印音频峰值：", peak)

print(
    "PCM16潜在削波采样点数：",
    clipped_samples
)

sf.write(
    float_path,
    watermarked_audio,
    sample_rate,
    subtype="FLOAT"
)

sf.write(
    pcm_path,
    watermarked_audio,
    sample_rate,
    subtype="PCM_16"
)

if clipped_samples > 0:
    print("警告：PCM16保存存在超幅量化风险")


# =====================================
# 10. 从磁盘重新读取辅助参数
# =====================================

loaded_metadata = load_metadata(
    key_path
)

print("\n辅助参数重新读取成功！")


# =====================================
# 11. FLOAT WAV重新提取
# =====================================

float_audio, float_sr = sf.read(
    float_path
)

assert float_sr == sample_rate

recovered_float, float_details = (
    extract_watermark(
        float_audio,
        loaded_metadata,
        return_details=True
    )
)

float_success = np.array_equal(
    watermark,
    recovered_float
)

print(
    "FLOAT WAV重新提取成功：",
    float_success
)


# =====================================
# 12. PCM16 WAV重新提取
# =====================================

pcm_audio, pcm_sr = sf.read(
    pcm_path
)

assert pcm_sr == sample_rate

recovered_pcm, pcm_details = (
    extract_watermark(
        pcm_audio,
        loaded_metadata,
        return_details=True
    )
)

pcm_success = np.array_equal(
    watermark,
    recovered_pcm
)

print(
    "PCM16 WAV重新提取成功：",
    pcm_success
)


# =====================================
# 13. 计算三种模式的实验指标
# =====================================

records = []

modes = [
    (
        "Memory",
        watermarked_audio,
        recovered_memory,
        memory_details
    ),
    (
        "FLOAT WAV",
        float_audio,
        recovered_float,
        float_details
    ),
    (
        "PCM16 WAV",
        pcm_audio,
        recovered_pcm,
        pcm_details
    )
]

for mode, marked, recovered, details in modes:

    metrics = evaluate(
        audio,
        marked,
        watermark,
        recovered,
        sample_rate
    )

    record = {
        "Mode": mode,
        "Alpha": alpha,
        **metrics,

        "InvalidPixels": details[
            "invalid_pixel_count"
        ],

        "ExactRecovery": bool(
            np.array_equal(
                watermark,
                recovered
            )
        ),

        "MetadataBytes": key_size,

        "EmbeddedSingularValues":
            total_singular_values
    }

    records.append(record)

df = pd.DataFrame(records)

df.to_csv(
    output_dir / "metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n实验指标汇总：")

print(
    df.to_string(index=False)
)


# =====================================
# 14. 分析每张秘密份额的恢复误差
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

share_records = []

for mode, marked, _, _ in modes:

    for i, segment in enumerate(
            loaded_metadata["segments"]):

        start = segment["start"]
        end = segment["end"]

        extracted_float = extract_single_share(
            marked[start:end],
            segment,
            return_float=True
        )

        extracted_integer = np.clip(
            np.rint(extracted_float),
            0,
            256
        ).astype(np.uint16)

        original_share = original_shares[i]

        errors = (
            extracted_float
            - original_share.astype(np.float64)
        )

        share_records.append({
            "Mode": mode,

            "Share": i + 1,

            "MaxFloatError": float(
                np.max(np.abs(errors))
            ),

            "MeanAbsoluteError": float(
                np.mean(np.abs(errors))
            ),

            "PixelAccuracy": float(
                np.mean(
                    extracted_integer
                    == original_share
                )
            ),

            "ExactRecovery": bool(
                np.array_equal(
                    extracted_integer,
                    original_share
                )
            )
        })

share_df = pd.DataFrame(
    share_records
)

share_df.to_csv(
    output_dir / "share_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n各份额提取误差：")

print(
    share_df.to_string(index=False)
)


# =====================================
# 15. 保存恢复水印图像
# =====================================

Image.fromarray(watermark).save(
    output_dir / "original_watermark.png"
)

Image.fromarray(recovered_memory).save(
    output_dir / "recovered_memory.png"
)

Image.fromarray(recovered_float).save(
    output_dir / "recovered_float.png"
)

Image.fromarray(recovered_pcm).save(
    output_dir / "recovered_pcm16.png"
)


# =====================================
# 16. 绘制水印恢复对比图
# =====================================

fig, axes = plt.subplots(
    2, 4, figsize=(16, 8)
)

images = [
    watermark,
    recovered_memory,
    recovered_float,
    recovered_pcm
]

titles = [
    "Original Watermark",
    "Memory Recovery",
    "FLOAT WAV Recovery",
    "PCM16 WAV Recovery"
]

for i, (image, title) in enumerate(
        zip(images, titles)):

    axes[0, i].imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[0, i].set_title(title)
    axes[0, i].axis("off")

    error = np.abs(
        watermark.astype(np.int32)
        - image.astype(np.int32)
    )

    axes[1, i].imshow(
        error,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[1, i].set_title(
        "Recovery Error"
    )

    axes[1, i].axis("off")

fig.tight_layout()

fig.savefig(
    output_dir / "watermark_comparison.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 17. 绘制音频波形对比
# =====================================

points = int(sample_rate * 0.02)

time_axis = np.arange(points) / sample_rate

fig, axes = plt.subplots(
    3, 1, figsize=(12, 8)
)

axes[0].plot(
    time_axis,
    audio[:points]
)

axes[0].set_title("Original Audio")

axes[1].plot(
    time_axis,
    watermarked_audio[:points]
)

axes[1].set_title("Watermarked Audio")

axes[2].plot(
    time_axis,
    watermarked_audio[:points]
    - audio[:points]
)

axes[2].set_title("Watermark Difference")
axes[2].set_xlabel("Time (s)")

fig.tight_layout()

fig.savefig(
    output_dir / "audio_comparison.png",
    dpi=300
)


# =====================================
# 18. 保存实验运行信息
# =====================================

summary = {
    "SampleRate": sample_rate,
    "Duration": len(audio) / sample_rate,
    "Alpha": alpha,
    "k": k,
    "n": n,
    "EmbeddingTimeSeconds": embedding_time,
    "ExtractionTimeSeconds": extraction_time,
    "PeakAmplitude": peak,
    "PotentialClippedSamples": clipped_samples,
    "MetadataBytes": key_size,
    "MemorySuccess": memory_success,
    "FloatSuccess": float_success,
    "PCM16Success": pcm_success,
    "AllCombinationsSuccess":
        all_combinations_success
}

pd.DataFrame([summary]).to_csv(
    output_dir / "experiment_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 19. 输出最终实验结论
# =====================================

print("\n" + "=" * 60)
print("完整SS-TD实验结果")

print("内存闭环：", memory_success)

print(
    "全部份额组合通过：",
    all_combinations_success
)

print("FLOAT文件闭环：", float_success)
print("PCM16文件闭环：", pcm_success)

if (
        memory_success
        and all_combinations_success
        and float_success
        and pcm_success):

    print("完整SS-TD无攻击闭环测试通过！")

elif (
        memory_success
        and all_combinations_success
        and float_success):

    print("核心算法与FLOAT文件闭环通过")
    print("PCM16量化误差需要进一步研究")

else:

    print("完整闭环尚未通过，需要继续调试")

print("实验结果保存位置：", output_dir)

print("=" * 60)

plt.show()

assert memory_success, "内存闭环失败"

assert all_combinations_success, (
    "存在合法份额组合恢复失败"
)

assert float_success, "FLOAT文件闭环失败"
