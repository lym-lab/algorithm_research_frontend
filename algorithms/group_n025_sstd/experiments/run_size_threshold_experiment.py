
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from PIL import Image

from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.metadata import save_metadata
from src.metrics import evaluate


# =====================================
# 1. 实验目录与参数
# =====================================

output_dir = (
    ROOT / "results" / "size_threshold_experiment"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

sizes = [64, 128, 256]

thresholds = [
    (2, 4),
    (4, 8)
]

alpha = 1.0
key1 = 173
key2 = 91
seed = 42


# =====================================
# 2. 读取原始音频
# =====================================

audio, sr = sf.read(
    ROOT / "data" / "audio" / "test_audio.wav"
)

if audio.ndim != 1:
    raise ValueError("实验音频必须为单声道")

# 补充30秒测试音频
# 将原有10秒合成音频重复三次
# 仅用于容量验证，不属于独立真实样本

long_audio = np.tile(audio, 3)

sf.write(
    output_dir / "test_audio_30s.wav",
    long_audio,
    sr,
    subtype="PCM_16"
)


# =====================================
# 3. 定义单组实验函数
# =====================================

def run_case(size, k, n, host_audio):

    duration = len(host_audio) / sr

    case_name = (
        f"size_{size}_k{k}_n{n}_"
        f"{duration:.0f}s"
    )

    case_dir = output_dir / case_name

    case_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    watermark = np.array(
        Image.open(
            ROOT / "data" / "watermarks"
            / f"cameraman_{size}.png"
        ).convert("L")
    )

    rows = int(
        np.sqrt(watermark.size / 2)
    )

    min_samples = 4 * n * rows ** 2

    record = {
        "Size": size,
        "k": k,
        "n": n,
        "Alpha": alpha,
        "Duration": duration,
        "RequiredSamples": min_samples,
        "MinimumDuration": min_samples / sr,
        "SingularValuesPerShare": rows,
        "TotalSingularValues": rows * n
    }

    print("\n" + "-" * 60)
    print("实验组：", case_name)

    print(
        "最低所需时长：",
        min_samples / sr
    )

    # ---------------------------------
    # 3.1 容量检查
    # ---------------------------------

    if len(host_audio) < min_samples:

        print("当前音频长度不足，记录并跳过")

        record["Status"] = (
            "InsufficientCapacity"
        )

        record["ExactRecovery"] = None

        return record, None

    # ---------------------------------
    # 3.2 水印嵌入
    # ---------------------------------

    start = perf_counter()

    marked, metadata = embed_watermark(
        host_audio,
        watermark,
        alpha=alpha,
        k=k,
        n=n,
        key1=key1,
        key2=key2,
        seed=seed
    )

    embed_time = perf_counter() - start

    # ---------------------------------
    # 3.3 内存闭环
    # ---------------------------------

    recovered_memory = extract_watermark(
        marked,
        metadata
    )

    memory_success = np.array_equal(
        watermark,
        recovered_memory
    )

    # ---------------------------------
    # 3.4 检查削波风险
    # ---------------------------------

    peak = float(
        np.max(np.abs(marked))
    )

    clipped_samples = int(
        np.count_nonzero(
            (marked < -1.0)
            | (marked > 32767 / 32768)
        )
    )

    # ---------------------------------
    # 3.5 保存辅助参数和PCM16
    # ---------------------------------

    key_path = case_dir / "watermark_key.npz"

    save_metadata(
        key_path,
        metadata
    )

    audio_path = case_dir / "watermarked.wav"

    sf.write(
        audio_path,
        marked,
        sr,
        subtype="PCM_16"
    )

    pcm_audio, pcm_sr = sf.read(
        audio_path
    )

    assert pcm_sr == sr

    # ---------------------------------
    # 3.6 提取水印
    # ---------------------------------

    start = perf_counter()

    recovered, details = extract_watermark(
        pcm_audio,
        metadata,
        return_details=True
    )

    extract_time = perf_counter() - start

    # ---------------------------------
    # 3.7 计算性能指标
    # ---------------------------------

    metrics = evaluate(
        host_audio,
        pcm_audio,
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

    record.update({
        "Status": "Completed",
        **metrics,
        "MemorySuccess": bool(memory_success),
        "ExactRecovery": exact,
        "PeakAmplitude": peak,
        "ClippedSamples": clipped_samples,
        "MetadataBytes": key_path.stat().st_size,
        "EmbeddingTime": embed_time,
        "ExtractionTime": extract_time,
        "InvalidPixels": details[
            "invalid_pixel_count"
        ]
    })

    # ---------------------------------
    # 3.8 保存恢复结果
    # ---------------------------------

    Image.fromarray(watermark).save(
        case_dir / "original.png"
    )

    Image.fromarray(recovered).save(
        case_dir / "recovered.png"
    )

    print("SNR：", metrics["SNR"])
    print("BER：", metrics["BER"])
    print("NC：", metrics["NC"])
    print("名义容量：", metrics["Capacity"])
    print("内存恢复：", memory_success)
    print("PCM16精确恢复：", exact)
    print("潜在削波点：", clipped_samples)
    print("辅助参数大小：", record["MetadataBytes"])

    return record, recovered


# =====================================
# 4. 运行10秒控制变量实验
# =====================================

records = []
images = {}

print("=" * 60)
print("不同水印尺寸与秘密共享门限实验")
print("=" * 60)

for k, n in thresholds:

    for size in sizes:

        record, recovered = run_case(
            size,
            k,
            n,
            audio
        )

        records.append(record)

        images[(size, k, n, 10)] = (
            recovered
        )


# =====================================
# 5. 补充30秒容量实验
# =====================================

for k, n in thresholds:

    record, recovered = run_case(
        256,
        k,
        n,
        long_audio
    )

    records.append(record)

    images[(256, k, n, 30)] = recovered


# =====================================
# 6. 保存CSV
# =====================================

df = pd.DataFrame(records)

df.to_csv(
    output_dir / "size_threshold_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("实验结果汇总")
print("=" * 60)

columns = [
    "Size",
    "k",
    "n",
    "Duration",
    "Status",
    "SNR",
    "BER",
    "NC",
    "Capacity",
    "MetadataBytes",
    "ExactRecovery"
]

print(
    df[columns].to_string(index=False)
)


# =====================================
# 7. 绘制10秒恢复水印对比
# =====================================

fig, axes = plt.subplots(
    2, 3,
    figsize=(12, 8)
)

for i, (k, n) in enumerate(thresholds):

    for j, size in enumerate(sizes):

        ax = axes[i, j]

        recovered = images[
            (size, k, n, 10)
        ]

        if recovered is None:

            ax.text(
                0.5, 0.5,
                "Insufficient\nCapacity",
                ha="center",
                va="center",
                transform=ax.transAxes
            )

        else:

            ax.imshow(
                recovered,
                cmap="gray",
                vmin=0,
                vmax=255
            )

        ax.set_title(
            f"{size}x{size}, ({k},{n})"
        )

        ax.axis("off")

fig.tight_layout()

fig.savefig(
    output_dir / "size_comparison_10s.png",
    dpi=300
)


# =====================================
# 8. 绘制30秒大水印恢复结果
# =====================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(12, 4)
)

original_256 = np.array(
    Image.open(
        ROOT / "data" / "watermarks"
        / "cameraman_256.png"
    ).convert("L")
)

axes[0].imshow(
    original_256,
    cmap="gray",
    vmin=0,
    vmax=255
)

axes[0].set_title("Original 256x256")

for i, (k, n) in enumerate(
        thresholds, start=1):

    recovered = images[
        (256, k, n, 30)
    ]

    if recovered is not None:

        axes[i].imshow(
            recovered,
            cmap="gray",
            vmin=0,
            vmax=255
        )

    axes[i].set_title(
        f"30s Audio ({k},{n})"
    )

for ax in axes:
    ax.axis("off")

fig.tight_layout()

fig.savefig(
    output_dir / "size_comparison_30s.png",
    dpi=300
)


# =====================================
# 9. 绘制10秒实验性能
# =====================================

valid = df[
    (df["Status"] == "Completed")
    & (df["Duration"] == 10)
].copy()

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 9)
)

metrics_to_plot = [
    ("SNR", "SNR (dB)"),
    ("BER", "Bit Error Rate"),
    ("Capacity", "Nominal Capacity (bps)"),
    ("MetadataBytes", "Metadata Size (bytes)")
]

for ax, (column, title) in zip(
        axes.ravel(),
        metrics_to_plot):

    for k, n in thresholds:

        subset = valid[
            (valid["k"] == k)
            & (valid["n"] == n)
        ].sort_values("Size")

        ax.plot(
            subset["Size"],
            subset[column],
            marker="o",
            label=f"({k},{n})"
        )

    ax.set_title(title)
    ax.set_xlabel("Watermark Size")
    ax.set_xticks(sizes)
    ax.grid(alpha=0.3)
    ax.legend()

fig.tight_layout()

fig.savefig(
    output_dir / "size_threshold_metrics.png",
    dpi=300
)

print("\n全部尺寸和门限实验运行结束！")
print("结果保存位置：", output_dir)

plt.show()
