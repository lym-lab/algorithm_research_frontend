
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from io import BytesIO
from PIL import Image

from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.metrics import evaluate
from src.metadata import save_metadata, load_metadata


# =====================================
# 1. 实验路径
# =====================================

input_dir = (
    ROOT / "data" / "audio"
    / "sqam_processed" / "10s_raw"
)

watermark_dir = (
    ROOT / "data" / "watermarks"
)

output_dir = (
    ROOT / "results"
    / "sqam_watermark_experiment"
)

output_dir.mkdir(
    parents=True, exist_ok=True
)

sample_dir = output_dir / "examples"
sample_dir.mkdir(exist_ok=True)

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

alpha_values = [0.25, 1.0]

k, n = 2, 4
key1, key2 = 173, 91
seed = 42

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

watermarks = {}

# 读取全部9张64×64水印

for name in watermark_names:

    path = watermark_dir / f"{name}_64.png"

    if not path.exists():
        raise FileNotFoundError(
            f"缺少水印图片：{path}"
        )

    image = np.array(
        Image.open(path).convert("L")
    )

    assert image.shape == (64, 64)

    watermarks[name] = image


# =====================================
# 3. 辅助函数
# =====================================

def image_entropy(image):

    counts = np.bincount(
        image.ravel(),
        minlength=256
    )

    probabilities = counts / counts.sum()
    probabilities = probabilities[
        probabilities > 0
    ]

    return float(
        -np.sum(
            probabilities
            * np.log2(probabilities)
        )
    )


def rms(audio):

    return float(
        np.sqrt(np.mean(audio ** 2))
    )


# 实际执行PCM16 WAV编码与解码
# 但不在硬盘保存每个音频文件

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

    stored, read_sr = sf.read(
        buffer,
        dtype="float64"
    )

    assert read_sr == sr

    return stored


# =====================================
# 4. 统计水印图像特征
# =====================================

image_records = []

for name, image in watermarks.items():

    singular_values = np.linalg.svd(
        image.astype(np.float64),
        compute_uv=False
    )

    energy = singular_values ** 2

    image_records.append({
        "Watermark": name,
        "Width": image.shape[1],
        "Height": image.shape[0],
        "MeanPixel": float(image.mean()),
        "StdPixel": float(image.std()),
        "Entropy": image_entropy(image),
        "LargestSingularValue":
            float(singular_values[0]),
        "Top10EnergyRatio":
            float(energy[:10].sum() / energy.sum())
            if energy.sum() > 0 else 0.0
    })

image_features = pd.DataFrame(
    image_records
)

image_features.to_csv(
    output_dir / "watermark_features.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 5. 初始化
# =====================================

records = []
examples = {}

selected_audio = [
    "s12.wav",
    "s49.wav",
    "s59.wav",
    "s64.wav"
]

total_cases = (
    len(manifest)
    * len(watermarks)
    * len(alpha_values)
)

case_index = 0

print("=" * 65)
print("SQAM不同水印内容对比实验")
print("=" * 65)

print("音频数量：", len(manifest))
print("水印种类：", len(watermarks))
print("Alpha：", alpha_values)
print("计划实验数量：", total_cases)


# =====================================
# 6. 逐音频、逐水印、逐Alpha实验
# =====================================

for item in manifest.itertuples(index=False):

    audio, sr = sf.read(
        input_dir / item.Audio,
        dtype="float64"
    )

    assert sr == 44100
    assert audio.ndim == 1
    assert len(audio) == 441000

    for name, watermark in watermarks.items():

        for alpha in alpha_values:

            case_index += 1

            print("\n" + "-" * 60)

            print(
                f"[{case_index}/{total_cases}]",
                item.Audio,
                name,
                "Alpha =", alpha
            )

            try:

                # ---------------------
                # 6.1 水印嵌入
                # ---------------------

                start = perf_counter()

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
                    perf_counter() - start
                )

                assert marked.shape == audio.shape

                assert np.all(
                    np.isfinite(marked)
                )

                # ---------------------
                # 6.2 内存精确恢复
                # ---------------------

                memory_recovered = extract_watermark(
                    marked,
                    metadata,
                    selected_indices=[1, 2]
                )

                memory_exact = bool(
                    np.array_equal(
                        watermark,
                        memory_recovered
                    )
                )

                # ---------------------
                # 6.3 辅助参数存储
                # ---------------------

                # 临时文件：避免保存360份
                # 重复的辅助参数文件

                meta_path = (
                    output_dir
                    / "_temp_metadata.npz"
                )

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

                # ---------------------
                # 6.4 PCM16文件往返
                # ---------------------

                pcm = pcm16_roundtrip(
                    marked,
                    sr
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

                # ---------------------
                # 6.5 水印提取
                # ---------------------

                start = perf_counter()

                recovered, details = (
                    extract_watermark(
                        pcm,
                        loaded_meta,
                        selected_indices=[1, 2],
                        return_details=True
                    )
                )

                extraction_time = (
                    perf_counter() - start
                )

                # ---------------------
                # 6.6 评价指标
                # ---------------------

                metrics = evaluate(
                    audio,
                    pcm,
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

                quality_pass = bool(
                    exact
                    and metrics["BER"] == 0
                    and metrics["SNR"] >= 20
                    and clipped_samples == 0
                )

                records.append({
                    "Audio": item.Audio,
                    "Category": item.Category,
                    "Subset": item.Subset,
                    "Watermark": name,
                    "Alpha": alpha,

                    **metrics,

                    "ImageEntropy":
                        image_entropy(watermark),

                    "OriginalRMS":
                        rms(audio),

                    "EmbeddingErrorRMS":
                        rms(marked - audio),

                    "StorageErrorRMS":
                        rms(pcm - marked),

                    "PotentialClippedSamples":
                        clipped_samples,

                    "InvalidPixels":
                        details["invalid_pixel_count"],

                    "MemoryExactRecovery":
                        memory_exact,

                    "ExactRecovery": exact,

                    "QualityPass": quality_pass,

                    "MetadataBytes":
                        metadata_bytes,

                    "EmbeddingTime":
                        embedding_time,

                    "ExtractionTime":
                        extraction_time,

                    "Status": "Completed"
                })

                print(
                    "SNR：",
                    round(metrics["SNR"], 6)
                )

                print("BER：", metrics["BER"])
                print("NC：", metrics["NC"])

                print("精确恢复：", exact)

                print(
                    "综合质量达标：",
                    quality_pass
                )

                # ---------------------
                # 6.7 保存典型结果
                # ---------------------

                if item.Audio in selected_audio:

                    examples[
                        (item.Audio, name, alpha)
                    ] = recovered.copy()

                    folder = (
                        sample_dir
                        / Path(item.Audio).stem
                        / f"alpha_{alpha}"
                    )

                    folder.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    Image.fromarray(
                        recovered
                    ).save(
                        folder / f"{name}_recovered.png"
                    )

            except Exception as error:

                records.append({
                    "Audio": item.Audio,
                    "Category": item.Category,
                    "Subset": item.Subset,
                    "Watermark": name,
                    "Alpha": alpha,
                    "Status": "Error",
                    "ErrorMessage": str(error)
                })

                print("实验异常：", error)

            # 每组实验结束保存CSV

            pd.DataFrame(records).to_csv(
                output_dir / "watermark_results.csv",
                index=False,
                encoding="utf-8-sig"
            )


# =====================================
# 7. 整理实验结果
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

temp_path = output_dir / "_temp_metadata.npz"

if temp_path.exists():
    temp_path.unlink()


# =====================================
# 8. 按水印及Alpha汇总
# =====================================

summary = valid.groupby(
    ["Watermark", "Alpha"],
    as_index=False
).agg(
    MeanSNR=("SNR", "mean"),
    StdSNR=("SNR", "std"),
    MinSNR=("SNR", "min"),

    MeanBER=("BER", "mean"),
    MeanNC=("NC", "mean"),

    MeanEmbeddingErrorRMS=(
        "EmbeddingErrorRMS", "mean"
    ),

    MeanMetadataBytes=(
        "MetadataBytes", "mean"
    ),

    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),

    QualityPassCount=(
        "QualityPass", "sum"
    ),

    CompletedCases=("Audio", "count")
)

summary.to_csv(
    output_dir / "watermark_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 9. 总体Alpha比较
# =====================================

alpha_summary = valid.groupby(
    "Alpha",
    as_index=False
).agg(
    MeanSNR=("SNR", "mean"),
    StdSNR=("SNR", "std"),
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

    CompletedCases=("Audio", "count")
)

alpha_summary.to_csv(
    output_dir / "alpha_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 10. 语音及扩展子集统计
# =====================================

subset_summary = valid.groupby(
    ["Subset", "Watermark", "Alpha"],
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

subset_summary.to_csv(
    output_dir / "subset_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 11. 绘制不同水印性能对比
# =====================================

fig, axes = plt.subplots(
    2, 2, figsize=(15, 10)
)

positions = np.arange(
    len(watermark_names)
)

plots = [
    ("MeanSNR", "Mean SNR (dB)"),
    ("MeanBER", "Mean BER"),
    ("ExactRecoveryRate", "Exact Recovery Rate"),
    ("MeanMetadataBytes", "Metadata Size (Bytes)")
]

for ax, (column, title) in zip(
        axes.ravel(), plots):

    for j, alpha in enumerate(alpha_values):

        part = summary[
            summary["Alpha"] == alpha
        ].set_index("Watermark").reindex(
            watermark_names
        )

        ax.bar(
            positions + (j - 0.5) * 0.36,
            part[column],
            width=0.36,
            label=f"Alpha={alpha}"
        )

    ax.set_title(title)

    ax.set_xticks(
        positions,
        watermark_names,
        rotation=45
    )

    ax.grid(
        axis="y", alpha=0.3
    )

    ax.legend()

axes[0, 0].axhline(
    20,
    linestyle="--"
)

axes[1, 0].set_ylim(0, 1.05)

fig.tight_layout()

fig.savefig(
    output_dir / "watermark_metrics.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 12. 绘制SNR热力图
# =====================================

for alpha in alpha_values:

    part = valid[
        valid["Alpha"] == alpha
    ]

    heatmap = part.pivot_table(
        index="Audio",
        columns="Watermark",
        values="SNR"
    )

    heatmap = heatmap.reindex(
        index=manifest["Audio"].tolist(),
        columns=watermark_names
    )

    fig, ax = plt.subplots(
        figsize=(13, 11)
    )

    im = ax.imshow(
        heatmap.values,
        aspect="auto",
        cmap="RdYlGn",
        vmin=10,
        vmax=40
    )

    ax.set_xticks(
        range(len(watermark_names)),
        watermark_names,
        rotation=45
    )

    ax.set_yticks(
        range(len(heatmap.index)),
        heatmap.index
    )

    ax.set_title(
        f"SNR Heatmap (Alpha={alpha})"
    )

    for i in range(len(heatmap.index)):

        for j in range(len(watermark_names)):

            value = heatmap.iloc[i, j]

            if np.isfinite(value):

                ax.text(
                    j, i,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8
                )

    fig.colorbar(
        im, ax=ax, label="SNR (dB)"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        / f"snr_heatmap_alpha_{alpha}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# =====================================
# 13. 九种水印恢复图像
# =====================================

for filename in selected_audio:

    fig, axes = plt.subplots(
        3, 9, figsize=(20, 7)
    )

    for j, name in enumerate(watermark_names):

        axes[0, j].imshow(
            watermarks[name],
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[0, j].set_title(
            name.capitalize()
        )

        axes[0, j].axis("off")

        for i, alpha in enumerate(
                alpha_values,
                start=1):

            image = examples.get(
                (filename, name, alpha)
            )

            if image is not None:

                axes[i, j].imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=255
                )

            axes[i, j].set_title(
                f"a={alpha}",
                fontsize=9
            )

            axes[i, j].axis("off")

    fig.suptitle(
        f"Watermark Recovery: {filename}"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        / f"{Path(filename).stem}_watermarks.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# =====================================
# 14. 输出最终统计
# =====================================

print("\n" + "=" * 65)
print("不同水印内容实验结果")
print("=" * 65)

print(
    summary.to_string(index=False)
)

print("\n不同Alpha总体比较：")

print(
    alpha_summary.to_string(index=False)
)

print("\n水印图像特征：")

print(
    image_features.to_string(index=False)
)

print("\n计划实验数量：", total_cases)

print("正常完成数量：", len(valid))

print(
    "异常实验数量：",
    total_cases - len(valid)
)

print(
    "PCM16精确恢复数量：",
    int(valid["ExactRecovery"].sum())
)

print(
    "综合质量达标数量：",
    int(valid["QualityPass"].sum())
)

print("结果保存位置：", output_dir)

print("\n不同水印内容实验全部结束！")

plt.show()
