
from pathlib import Path
from time import perf_counter
from io import BytesIO
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from PIL import Image
from itertools import combinations

from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.metadata import save_metadata, load_metadata
from src.metrics import evaluate


# =====================================
# 1. 实验路径
# =====================================

raw_dir = (
    ROOT / "data" / "audio"
    / "sqam_processed" / "10s_raw"
)

full_dir = (
    ROOT / "data" / "audio"
    / "sqam_processed" / "full"
)

watermark_dir = ROOT / "data" / "watermarks"

output_dir = (
    ROOT / "results"
    / "sqam_size_threshold_experiment"
)

output_dir.mkdir(
    parents=True, exist_ok=True
)

example_dir = output_dir / "examples"
example_dir.mkdir(exist_ok=True)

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

SR = 44100
ALPHA = 0.25

KEY1 = 173
KEY2 = 91
SEED = 42

sizes = [64, 128, 256]

thresholds = [
    (2, 4),
    (4, 8)
]

watermark_names = [
    "airplane",
    "baboon",
    "barbara",
    "boat",
    "cameraman",
    "elaine",
    "lena",
    "man",
    "peppers"
]

# 依据此前已经运行成功的
# 合成音频容量实验设置最低采样点数
# 适用于当前变换参数

minimum_samples = {
    (64, 4): 32400,
    (64, 8): 64800,
    (128, 4): 129600,
    (128, 8): 259200,
    (256, 4): 524176,
    (256, 8): 1048352
}


# =====================================
# 3. 加载全部27张水印
# =====================================

watermarks = {}

for size in sizes:

    for name in watermark_names:

        path = (
            watermark_dir
            / f"{name}_{size}.png"
        )

        if not path.exists():

            raise FileNotFoundError(
                f"缺少水印图片：{path}"
            )

        image = np.array(
            Image.open(path).convert("L"),
            dtype=np.uint8
        )

        assert image.shape == (
            size, size
        )

        watermarks[(name, size)] = image

print("成功加载水印数量：", len(watermarks))


# =====================================
# 4. 辅助函数
# =====================================

def pcm16_roundtrip(audio, sr):

    buffer = BytesIO()

    sf.write(
        buffer,
        audio,
        sr,
        format="WAV",
        subtype="PCM_16"
    )

    buffer.seek(0)

    result, read_sr = sf.read(
        buffer,
        dtype="float64"
    )

    assert read_sr == sr

    return result


def rms(audio):

    return float(
        np.sqrt(np.mean(audio ** 2))
    )


def center_crop(audio, seconds, sr):

    target = int(seconds * sr)

    if len(audio) < target:

        raise ValueError("音频长度不足")

    start = (
        len(audio) - target
    ) // 2

    return audio[
        start:start + target
    ].copy()


# =====================================
# 5. 准备10秒及25秒实验音频
# =====================================

audio_cases = []

for item in manifest.itertuples(index=False):

    raw_audio, raw_sr = sf.read(
        raw_dir / item.Audio,
        dtype="float64"
    )

    assert raw_sr == SR
    assert raw_audio.ndim == 1
    assert len(raw_audio) == 10 * SR

    audio_cases.append({
        "Audio": item.Audio,
        "Category": item.Category,
        "Subset": item.Subset,
        "Duration": 10,
        "Data": raw_audio
    })

    full_audio, full_sr = sf.read(
        full_dir / item.Audio,
        dtype="float64"
    )

    assert full_sr == SR
    assert full_audio.ndim == 1

    if len(full_audio) >= 25 * SR:

        cropped = center_crop(
            full_audio,
            25,
            SR
        )

        audio_cases.append({
            "Audio": item.Audio,
            "Category": item.Category,
            "Subset": item.Subset,
            "Duration": 25,
            "Data": cropped
        })


print("\n" + "=" * 65)
print("SQAM水印尺寸与秘密共享门限实验")
print("=" * 65)

print(
    "10秒音频数量：",
    sum(
        x["Duration"] == 10
        for x in audio_cases
    )
)

print(
    "25秒音频数量：",
    sum(
        x["Duration"] == 25
        for x in audio_cases
    )
)

print("Alpha：", ALPHA)
print("水印尺寸：", sizes)
print("秘密共享门限：", thresholds)

total_cases = (
    len(audio_cases)
    * len(watermarks)
    * len(thresholds)
)

print("计划实验数量：", total_cases)


# =====================================
# 6. 初始化记录
# =====================================

records = []

case_index = 0

result_path = (
    output_dir / "size_threshold_results.csv"
)

representative_audio = [
    "s12.wav",
    "s49.wav",
    "s59.wav",
    "s64.wav"
]


# =====================================
# 7. 开始控制变量实验
# =====================================

with tempfile.TemporaryDirectory() as temp_dir:

    meta_path = (
        Path(temp_dir) / "metadata.npz"
    )

    for item in audio_cases:

        audio = item["Data"]
        duration = item["Duration"]

        for size in sizes:

            for name in watermark_names:

                watermark = watermarks[
                    (name, size)
                ]

                for k, n in thresholds:

                    case_index += 1

                    required = minimum_samples[
                        (size, n)
                    ]

                    base_record = {
                        "Audio": item["Audio"],
                        "Category": item["Category"],
                        "Subset": item["Subset"],
                        "Duration": duration,
                        "Watermark": name,
                        "Size": size,
                        "k": k,
                        "n": n,
                        "Alpha": ALPHA,
                        "AudioSamples": len(audio),
                        "MinimumSamples": required,
                        "MinimumDuration":
                            required / SR
                    }

                    print("\n" + "-" * 60)

                    print(
                        f"[{case_index}/{total_cases}]",
                        item["Audio"],
                        f"{duration}s",
                        name,
                        f"{size}x{size}",
                        f"({k},{n})"
                    )

                    # ---------------------
                    # 7.1 容量检查
                    # ---------------------

                    if len(audio) < required:

                        records.append({
                            **base_record,
                            "Status":
                                "InsufficientCapacity"
                        })

                        print("容量不足，记录并跳过")

                        continue

                    try:

                        # -----------------
                        # 7.2 水印嵌入
                        # -----------------

                        start = perf_counter()

                        marked, metadata = (
                            embed_watermark(
                                audio,
                                watermark,
                                alpha=ALPHA,
                                k=k,
                                n=n,
                                key1=KEY1,
                                key2=KEY2,
                                seed=SEED
                            )
                        )

                        embedding_time = (
                            perf_counter() - start
                        )

                        assert marked.shape == audio.shape

                        assert np.all(
                            np.isfinite(marked)
                        )

                        indices = list(
                            range(1, k + 1)
                        )

                        # -----------------
                        # 7.3 内存恢复
                        # -----------------

                        memory_recovered = (
                            extract_watermark(
                                marked,
                                metadata,
                                selected_indices=indices
                            )
                        )

                        memory_exact = bool(
                            np.array_equal(
                                watermark,
                                memory_recovered
                            )
                        )

                        # -----------------
                        # 7.4 辅助参数存储
                        # -----------------

                        save_metadata(
                            meta_path,
                            metadata
                        )

                        metadata_bytes = (
                            meta_path.stat().st_size
                        )

                        loaded_meta = load_metadata(
                            meta_path
                        )

                        # -----------------
                        # 7.5 PCM16编码解码
                        # -----------------

                        pcm = pcm16_roundtrip(
                            marked,
                            SR
                        )

                        assert pcm.shape == audio.shape

                        clipped_samples = int(
                            np.count_nonzero(
                                (marked < -1.0)
                                | (
                                    marked
                                    > 32767 / 32768
                                )
                            )
                        )

                        # -----------------
                        # 7.6 水印提取
                        # -----------------

                        start = perf_counter()

                        recovered, details = (
                            extract_watermark(
                                pcm,
                                loaded_meta,
                                selected_indices=indices,
                                return_details=True
                            )
                        )

                        extraction_time = (
                            perf_counter() - start
                        )

                        # -----------------
                        # 7.7 性能评价
                        # -----------------

                        metrics = evaluate(
                            audio,
                            pcm,
                            watermark,
                            recovered,
                            SR
                        )

                        exact = bool(
                            np.array_equal(
                                watermark,
                                recovered
                            )
                        )

                        quality_pass = bool(
                            exact
                            and metrics["BER"] == 0
                            and metrics["SNR"] >= 20
                            and clipped_samples == 0
                        )

                        payload_bits = (
                            size * size * 8
                        )

                        # 统计原始水印名义容量
                        # 不代表实际独立嵌入比特率

                        nominal_capacity = (
                            payload_bits / duration
                        )

                        # -----------------
                        # 7.8 典型门限组合验证
                        # -----------------

                        combination_count = None
                        combination_pass = None

                        # 不遍历全部实验的所有组合
                        # 仅在代表性音频上验证

                        if (
                            item["Audio"] == "s12.wav"
                            and name == "cameraman"
                        ):

                            all_combinations = list(
                                combinations(
                                    range(1, n + 1),
                                    k
                                )
                            )

                            combination_count = len(
                                all_combinations
                            )

                            combination_pass = 0

                            for group in all_combinations:

                                group_recovered = (
                                    extract_watermark(
                                        pcm,
                                        loaded_meta,
                                        selected_indices=list(group)
                                    )
                                )

                                if np.array_equal(
                                    watermark,
                                    group_recovered
                                ):

                                    combination_pass += 1

                        # -----------------
                        # 7.9 保存实验记录
                        # -----------------

                        records.append({
                            **base_record,
                            **metrics,

                            "OriginalRMS":
                                rms(audio),

                            "EmbeddingErrorRMS":
                                rms(marked - audio),

                            "StorageErrorRMS":
                                rms(pcm - marked),

                            "MemoryExactRecovery":
                                memory_exact,

                            "ExactRecovery":
                                exact,

                            "QualityPass":
                                quality_pass,

                            "PotentialClippedSamples":
                                clipped_samples,

                            "InvalidPixels":
                                details[
                                    "invalid_pixel_count"
                                ],

                            "PayloadBits":
                                payload_bits,

                            "NominalCapacity":
                                nominal_capacity,

                            "MetadataBytes":
                                metadata_bytes,

                            "MetadataToPayloadRatio":
                                metadata_bytes / (size * size),

                            "EmbeddingTime":
                                embedding_time,

                            "ExtractionTime":
                                extraction_time,

                            "CombinationCount":
                                combination_count,

                            "CombinationPass":
                                combination_pass,

                            "Status":
                                "Completed"
                        })

                        print(
                            "SNR：",
                            round(
                                metrics["SNR"], 6
                            )
                        )

                        print("BER：", metrics["BER"])
                        print("NC：", metrics["NC"])

                        print(
                            "名义容量：",
                            nominal_capacity,
                            "bps"
                        )

                        print(
                            "辅助参数大小：",
                            metadata_bytes,
                            "bytes"
                        )

                        print("精确恢复：", exact)

                        print(
                            "综合质量达标：",
                            quality_pass
                        )

                        if combination_count is not None:

                            print(
                                "合法份额组合验证：",
                                combination_pass,
                                "/",
                                combination_count
                            )

                        # -----------------
                        # 7.10 保存典型恢复图
                        # -----------------

                        if (
                            item["Audio"]
                            in representative_audio
                            and name == "cameraman"
                        ):

                            folder = (
                                example_dir
                                / Path(item["Audio"]).stem
                                / f"{duration}s"
                                / f"{size}_k{k}_n{n}"
                            )

                            folder.mkdir(
                                parents=True,
                                exist_ok=True
                            )

                            Image.fromarray(
                                watermark
                            ).save(
                                folder / "original.png"
                            )

                            Image.fromarray(
                                recovered.astype(np.uint8)
                            ).save(
                                folder / "recovered.png"
                            )

                            error_image = np.abs(
                                watermark.astype(np.int16)
                                - recovered.astype(np.int16)
                            ).astype(np.uint8)

                            Image.fromarray(
                                error_image
                            ).save(
                                folder / "error.png"
                            )

                    except Exception as error:

                        records.append({
                            **base_record,
                            "Status": "Error",
                            "ErrorMessage": str(error)
                        })

                        print("实验异常：", error)

                    # 定期保存实验进度

                    if case_index % 10 == 0:

                        pd.DataFrame(records).to_csv(
                            result_path,
                            index=False,
                            encoding="utf-8-sig"
                        )


# =====================================
# 8. 保存详细结果
# =====================================

df = pd.DataFrame(records)

df.to_csv(
    result_path,
    index=False,
    encoding="utf-8-sig"
)

valid = df[
    df["Status"] == "Completed"
].copy()

insufficient = df[
    df["Status"] == "InsufficientCapacity"
].copy()

errors = df[
    df["Status"] == "Error"
].copy()

insufficient.to_csv(
    output_dir / "insufficient_capacity.csv",
    index=False,
    encoding="utf-8-sig"
)

errors.to_csv(
    output_dir / "errors.csv",
    index=False,
    encoding="utf-8-sig"
)

if valid.empty:

    raise RuntimeError("没有有效实验结果")


# =====================================
# 9. 按尺寸、门限和时长汇总
# =====================================

summary = valid.groupby(
    ["Duration", "Size", "k", "n"],
    as_index=False
).agg(
    MeanSNR=("SNR", "mean"),
    StdSNR=("SNR", "std"),
    MinSNR=("SNR", "min"),

    MeanBER=("BER", "mean"),
    MeanNC=("NC", "mean"),

    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),

    ExactRecoveryCount=(
        "ExactRecovery", "sum"
    ),

    QualityPassCount=(
        "QualityPass", "sum"
    ),

    MeanCapacity=(
        "NominalCapacity", "mean"
    ),

    MeanMetadataBytes=(
        "MetadataBytes", "mean"
    ),

    MeanMetadataRatio=(
        "MetadataToPayloadRatio", "mean"
    ),

    MeanEmbeddingTime=(
        "EmbeddingTime", "mean"
    ),

    MeanExtractionTime=(
        "ExtractionTime", "mean"
    ),

    CompletedCases=(
        "Audio", "count"
    )
)

summary.to_csv(
    output_dir / "size_threshold_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 10. 按水印内容汇总
# =====================================

watermark_summary = valid.groupby(
    [
        "Duration",
        "Size",
        "k",
        "n",
        "Watermark"
    ],
    as_index=False
).agg(
    MeanSNR=("SNR", "mean"),
    MeanBER=("BER", "mean"),
    MeanNC=("NC", "mean"),

    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),

    CompletedCases=("Audio", "count")
)

watermark_summary.to_csv(
    output_dir / "watermark_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 11. 保存门限组合验证结果
# =====================================

combination_results = valid[
    valid["CombinationCount"].notna()
]

combination_results.to_csv(
    output_dir / "combination_results.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 12. 绘制综合性能对比图
# =====================================

for duration in [10, 25]:

    part = summary[
        summary["Duration"] == duration
    ]

    if part.empty:
        continue

    fig, axes = plt.subplots(
        2, 3, figsize=(17, 10)
    )

    plots = [
        ("MeanSNR", "Mean SNR (dB)"),
        ("MeanBER", "Mean BER"),
        ("ExactRecoveryRate", "Exact Recovery Rate"),
        ("MeanCapacity", "Nominal Capacity (bps)"),
        ("MeanMetadataBytes", "Metadata Size (Bytes)"),
        ("MeanEmbeddingTime", "Embedding Time (s)")
    ]

    positions = np.arange(len(sizes))

    for ax, (column, title) in zip(
            axes.ravel(), plots):

        for j, (k, n) in enumerate(thresholds):

            values = part[
                (part["k"] == k)
                & (part["n"] == n)
            ].set_index("Size").reindex(
                sizes
            )

            ax.bar(
                positions + (j - 0.5) * 0.36,
                values[column],
                width=0.36,
                label=f"({k},{n})"
            )

            # 对容量不足或缺失数据进行标记

            for i, value in enumerate(
                    values[column]):

                if pd.isna(value):

                    ax.text(
                        positions[i] + (j - 0.5) * 0.36,
                        0.03,
                        "N/A",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        fontsize=8
                    )

        ax.set_title(title)

        ax.set_xticks(
            positions,
            ["64x64", "128x128", "256x256"]
        )

        ax.grid(
            axis="y",
            alpha=0.3
        )

        ax.legend()

    axes[0, 0].axhline(
        20,
        linestyle="--",
        color="gray"
    )

    axes[0, 2].set_ylim(
        0, 1.05
    )

    if (part["MeanBER"] == 0).all():

        axes[0, 1].set_ylim(
            0, 0.01
        )

        axes[0, 1].text(
            0.5, 0.5,
            "All completed BER = 0",
            transform=axes[0, 1].transAxes,
            ha="center"
        )

    fig.suptitle(
        f"Size and Threshold Experiment ({duration}s)"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        / f"metrics_{duration}s.png",
        dpi=300,
        bbox_inches="tight"
    )


# =====================================
# 13. 绘制最低音频时长对比图
# =====================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

positions = np.arange(len(sizes))

for j, (k, n) in enumerate(thresholds):

    values = [
        minimum_samples[(size, n)] / SR
        for size in sizes
    ]

    bars = ax.bar(
        positions + (j - 0.5) * 0.36,
        values,
        width=0.36,
        label=f"({k},{n})"
    )

    ax.bar_label(
        bars,
        fmt="%.2f"
    )

ax.axhline(
    10,
    linestyle="--",
    label="10-second Audio"
)

ax.axhline(
    25,
    linestyle=":",
    label="25-second Audio"
)

ax.set_xticks(
    positions,
    ["64x64", "128x128", "256x256"]
)

ax.set_ylabel(
    "Minimum Duration (s)"
)

ax.set_title(
    "Minimum Carrier Audio Duration"
)

ax.set_ylim(0, 28)

ax.legend()
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    output_dir / "minimum_duration.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 14. 辅助参数开销分析
# =====================================

part25 = summary[
    summary["Duration"] == 25
]

if not part25.empty:

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    for k, n in thresholds:

        part = part25[
            (part25["k"] == k)
            & (part25["n"] == n)
        ].sort_values("Size")

        axes[0].plot(
            part["Size"],
            part["MeanMetadataBytes"] / 1024,
            marker="o",
            label=f"({k},{n})"
        )

        axes[1].plot(
            part["Size"],
            part["MeanMetadataRatio"],
            marker="o",
            label=f"({k},{n})"
        )

    axes[0].set_title(
        "Metadata Storage Overhead"
    )

    axes[0].set_ylabel(
        "Metadata Size (KiB)"
    )

    axes[1].set_title(
        "Metadata / Raw Payload Ratio"
    )

    axes[1].set_ylabel(
        "Size Ratio"
    )

    for ax in axes:

        ax.set_xlabel("Watermark Size")

        ax.set_xticks(sizes)

        ax.legend()

        ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "metadata_overhead.png",
        dpi=300,
        bbox_inches="tight"
    )


# =====================================
# 15. 输出最终实验统计
# =====================================

print("\n" + "=" * 70)
print("SQAM尺寸与门限实验结果汇总")
print("=" * 70)

print(
    summary.to_string(index=False)
)

print("\n合法份额组合验证：")

print(
    combination_results[
        [
            "Audio",
            "Duration",
            "Size",
            "k",
            "n",
            "CombinationCount",
            "CombinationPass"
        ]
    ].to_string(index=False)
)

print("\n容量不足组数：", len(insufficient))

print("计划实验组数：", total_cases)
print("实际记录组数：", len(df))
print("正常完成组数：", len(valid))
print("异常实验组数：", len(errors))

print(
    "PCM16精确恢复数量：",
    int(valid["ExactRecovery"].sum()),
    "/",
    len(valid)
)

print(
    "综合质量达标数量：",
    int(valid["QualityPass"].sum()),
    "/",
    len(valid)
)

print(
    "统计数量核对：",
    len(valid)
    + len(insufficient)
    + len(errors)
    == total_cases
)

print("结果保存位置：", output_dir)

print("\nSQAM尺寸与门限实验全部结束！")

plt.show()
