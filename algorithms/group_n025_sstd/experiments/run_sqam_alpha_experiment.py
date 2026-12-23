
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

from src.extraction import (
    extract_watermark,
    extract_single_share
)

from src.encryption import encrypt
from src.secret_sharing import split_secret

from src.metadata import (
    save_metadata,
    load_metadata
)

from src.metrics import evaluate


# =====================================
# 1. 实验目录
# =====================================

input_dir = (
    ROOT / "data" / "audio"
    / "sqam_processed" / "10s_raw"
)

output_dir = (
    ROOT / "results" / "sqam_alpha_experiment"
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
    0.01, 0.05, 0.1, 0.25, 0.5,
    1.0, 1.5, 2.0, 2.5, 3.0
]

k, n = 2, 4
key1, key2 = 173, 91
seed = 42

snr_target = 20.0

watermark = np.array(
    Image.open(
        ROOT / "data" / "watermarks"
        / "cameraman_64.png"
    ).convert("L")
)

assert watermark.shape == (64, 64)

original_shares = split_secret(
    encrypt(watermark, key1, key2),
    k=k,
    n=n,
    seed=seed
)


def rms(audio):

    audio = np.asarray(
        audio,
        dtype=np.float64
    )

    return float(
        np.sqrt(np.mean(audio ** 2))
    )


records = []
images = {}

total_cases = (
    len(manifest) * len(alpha_values)
)

case_index = 0

print("=" * 70)
print("SQAM真实音频嵌入强度控制变量实验")
print("=" * 70)

print("音频数量：", len(manifest))
print("Alpha列表：", alpha_values)
print("总实验组数：", total_cases)


# =====================================
# 3. 逐音频、逐Alpha开展实验
# =====================================

for item in manifest.itertuples(index=False):

    filename = item.Audio

    audio, sr = sf.read(
        input_dir / filename,
        dtype="float64"
    )

    assert sr == 44100
    assert audio.ndim == 1
    assert len(audio) == 441000

    original_rms = rms(audio)

    original_peak = float(
        np.max(np.abs(audio))
    )

    print("\n" + "=" * 70)
    print("当前音频：", filename)
    print("类别：", item.Category)
    print("原始RMS：", original_rms)

    for alpha in alpha_values:

        case_index += 1

        case_dir = (
            output_dir
            / Path(filename).stem
            / f"alpha_{alpha}"
        )

        case_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        print("\n" + "-" * 65)

        print(
            f"[{case_index}/{total_cases}]",
            filename,
            "Alpha =", alpha
        )

        try:

            # -------------------------
            # 3.1 水印嵌入
            # -------------------------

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

            embed_time = (
                perf_counter() - start
            )

            assert marked.shape == audio.shape
            assert np.all(np.isfinite(marked))

            marked_peak = float(
                np.max(np.abs(marked))
            )

            clipped_samples = int(
                np.count_nonzero(
                    (marked < -1.0)
                    | (marked > 32767 / 32768)
                )
            )

            # 嵌入阶段本身产生的失真

            embedding_error_rms = rms(
                marked - audio
            )

            # -------------------------
            # 3.2 内存恢复验证
            # -------------------------

            memory_recovered = (
                extract_watermark(
                    marked,
                    metadata,
                    selected_indices=[1, 2]
                )
            )

            memory_exact = bool(
                np.array_equal(
                    watermark,
                    memory_recovered
                )
            )

            # -------------------------
            # 3.3 保存辅助参数
            # -------------------------

            key_path = (
                case_dir / "metadata.npz"
            )

            save_metadata(
                key_path,
                metadata
            )

            loaded_meta = load_metadata(
                key_path
            )

            # -------------------------
            # 3.4 保存PCM16音频
            # -------------------------

            wav_path = (
                case_dir / "watermarked.wav"
            )

            sf.write(
                wav_path,
                marked,
                sr,
                subtype="PCM_16"
            )

            pcm, pcm_sr = sf.read(
                wav_path
            )

            assert pcm_sr == sr
            assert pcm.shape == audio.shape

            # -------------------------
            # 3.5 从实际文件提取
            # -------------------------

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

            # -------------------------
            # 3.6 分析份额恢复误差
            # -------------------------

            share_errors = []

            share_accuracies = []

            for i, segment in enumerate(
                    loaded_meta["segments"]):

                left = segment["start"]
                right = segment["end"]

                restored_float = (
                    extract_single_share(
                        pcm[left:right],
                        segment,
                        return_float=True
                    )
                )

                error = np.abs(
                    restored_float
                    - original_shares[i].astype(
                        np.float64
                    )
                )

                share_errors.append(
                    float(np.max(error))
                )

                restored_int = np.clip(
                    np.rint(restored_float),
                    0,
                    256
                ).astype(np.uint16)

                share_accuracies.append(
                    float(np.mean(
                        restored_int
                        == original_shares[i]
                    ))
                )

            # -------------------------
            # 3.7 计算失真及质量条件
            # -------------------------

            total_error_rms = rms(
                pcm - audio
            )

            storage_error_rms = rms(
                pcm - marked
            )

            quality_pass = bool(
                metrics["SNR"] >= snr_target
                and metrics["BER"] == 0
                and exact
                and clipped_samples == 0
            )

            # -------------------------
            # 3.8 记录完整结果
            # -------------------------

            record = {
                "Audio": filename,
                "Category": item.Category,
                "Subset": item.Subset,
                "Alpha": alpha,

                **metrics,

                "OriginalRMS": original_rms,
                "OriginalPeak": original_peak,
                "MarkedPeak": marked_peak,

                "EmbeddingErrorRMS":
                    embedding_error_rms,

                "StorageErrorRMS":
                    storage_error_rms,

                "TotalErrorRMS":
                    total_error_rms,

                "PotentialClippedSamples":
                    clipped_samples,

                "MaxShareError":
                    max(share_errors),

                "MeanShareAccuracy":
                    np.mean(share_accuracies),

                "InvalidPixels":
                    details["invalid_pixel_count"],

                "MemoryExactRecovery":
                    memory_exact,

                "ExactRecovery": exact,

                "QualityPass": quality_pass,

                "MetadataBytes":
                    key_path.stat().st_size,

                "EmbeddingTime": embed_time,

                "ExtractionTime":
                    extraction_time,

                "Status": "Completed"
            }

            records.append(record)

            Image.fromarray(
                recovered
            ).save(
                case_dir / "recovered.png"
            )

            images[(filename, alpha)] = (
                recovered.copy()
            )

            print(
                "SNR：",
                round(metrics["SNR"], 6)
            )

            print("BER：", metrics["BER"])
            print("NC：", metrics["NC"])

            print(
                "嵌入误差RMS：",
                embedding_error_rms
            )

            print(
                "存储误差RMS：",
                storage_error_rms
            )

            print(
                "最大份额误差：",
                max(share_errors)
            )

            print(
                "潜在削波点：",
                clipped_samples
            )

            print(
                "内存精确恢复：",
                memory_exact
            )

            print(
                "PCM16精确恢复：",
                exact
            )

            print(
                "满足综合质量条件：",
                quality_pass
            )

        except Exception as error:

            records.append({
                "Audio": filename,
                "Category": item.Category,
                "Subset": item.Subset,
                "Alpha": alpha,
                "Status": "Error",
                "ErrorMessage": str(error)
            })

            print("本组实验异常：", error)

        # 每组完成后保存，避免结果丢失

        pd.DataFrame(records).to_csv(
            output_dir / "alpha_results.csv",
            index=False,
            encoding="utf-8-sig"
        )


# =====================================
# 4. 保存实验结果
# =====================================

df = pd.DataFrame(records)

valid = df[
    df["Status"] == "Completed"
].copy()

if valid.empty:
    raise RuntimeError("没有正常完成的实验")

df[
    df["Status"] == "Error"
].to_csv(
    output_dir / "errors.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 5. 按Alpha汇总全部音频
# =====================================

summary = valid.groupby(
    "Alpha",
    as_index=False
).agg(
    MeanSNR=("SNR", "mean"),
    StdSNR=("SNR", "std"),
    MinSNR=("SNR", "min"),
    MaxSNR=("SNR", "max"),

    MeanBER=("BER", "mean"),
    MeanNC=("NC", "mean"),

    MeanEmbeddingErrorRMS=(
        "EmbeddingErrorRMS", "mean"
    ),

    MeanMaxShareError=(
        "MaxShareError", "mean"
    ),

    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),

    ExactRecoveryCount=(
        "ExactRecovery", "sum"
    ),

    QualityPassCount=(
        "QualityPass", "sum"
    ),

    TotalClippedSamples=(
        "PotentialClippedSamples", "sum"
    ),

    CompletedCases=("Audio", "count")
)

summary.to_csv(
    output_dir / "alpha_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 6. 语音与扩展音频分别统计
# =====================================

subset_summary = valid.groupby(
    ["Subset", "Alpha"],
    as_index=False
).agg(
    MeanSNR=("SNR", "mean"),
    StdSNR=("SNR", "std"),
    MeanBER=("BER", "mean"),
    MeanNC=("NC", "mean"),

    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),

    QualityPassCount=(
        "QualityPass", "sum"
    ),

    CompletedCases=("Audio", "count")
)

subset_summary.to_csv(
    output_dir / "subset_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 7. 不同类别分别统计
# =====================================

category_summary = valid.groupby(
    ["Category", "Alpha"],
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

category_summary.to_csv(
    output_dir / "category_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 8. 筛选每段音频最佳Alpha
# =====================================

best_records = []

for item in manifest.itertuples(index=False):

    subset = valid[
        valid["Audio"] == item.Audio
    ].copy()

    if subset.empty:

        best_records.append({
            "Audio": item.Audio,
            "Status": "NoResult"
        })

        continue

    # 优先选择精确恢复且无削波的配置

    eligible = subset[
        (subset["ExactRecovery"] == True)
        & (subset["BER"] == 0)
        & (
            subset["PotentialClippedSamples"]
            == 0
        )
    ].copy()

    if eligible.empty:

        best_records.append({
            "Audio": item.Audio,
            "Category": item.Category,
            "Status": "NoEligibleAlpha"
        })

        continue

    # 在合格候选中选择SNR最高的Alpha

    best = eligible.sort_values(
        ["SNR", "MaxShareError"],
        ascending=[False, True]
    ).iloc[0]

    best_records.append({
        "Audio": item.Audio,
        "Category": item.Category,
        "OriginalRMS": best["OriginalRMS"],
        "BestAlpha": best["Alpha"],
        "BestSNR": best["SNR"],
        "BER": best["BER"],
        "NC": best["NC"],
        "MaxShareError": best["MaxShareError"],
        "QualityPass": best["QualityPass"],
        "Status": "Completed"
    })

best_df = pd.DataFrame(best_records)

best_df.to_csv(
    output_dir / "best_alpha_per_audio.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 9. 绘制总体Alpha性能曲线
# =====================================

fig, axes = plt.subplots(
    2, 3, figsize=(17, 10)
)

plots = [
    ("MeanSNR", "Mean SNR (dB)"),
    ("MeanBER", "Mean BER"),
    ("MeanNC", "Mean NC"),
    ("ExactRecoveryRate", "Exact Recovery Rate"),
    ("QualityPassCount", "Quality Pass Count"),
    (
        "MeanEmbeddingErrorRMS",
        "Mean Embedding Error RMS"
    )
]

for ax, (column, title) in zip(
        axes.ravel(), plots):

    ax.plot(
        summary["Alpha"],
        summary[column],
        marker="o"
    )

    ax.set_title(title)
    ax.set_xlabel("Alpha")
    ax.set_xscale("log")
    ax.set_xticks(alpha_values)

    ax.set_xticklabels(
        [str(a) for a in alpha_values],
        rotation=45
    )

    ax.grid(alpha=0.3)

axes[0, 0].axhline(
    20,
    linestyle="--",
    label="20 dB Reference"
)

axes[0, 0].legend()

axes[0, 2].ticklabel_format(
    axis="y",
    style="plain",
    useOffset=False
)

axes[1, 0].set_ylim(-0.02, 1.02)
axes[1, 1].set_ylim(0, 21)

fig.tight_layout()

fig.savefig(
    output_dir / "alpha_metrics.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 10. 绘制语音与扩展音频对比
# =====================================

fig, axes = plt.subplots(
    1, 3, figsize=(16, 5)
)

for ax, column, title in zip(
        axes,
        [
            "MeanSNR",
            "MeanBER",
            "ExactRecoveryRate"
        ],
        [
            "Mean SNR (dB)",
            "Mean BER",
            "Exact Recovery Rate"
        ]):

    for subset_name in [
        "Speech", "Extended"
    ]:

        subset = subset_summary[
            subset_summary["Subset"]
            == subset_name
        ].sort_values("Alpha")

        ax.plot(
            subset["Alpha"],
            subset[column],
            marker="o",
            label=subset_name
        )

    ax.set_title(title)
    ax.set_xlabel("Alpha")
    ax.set_xscale("log")
    ax.grid(alpha=0.3)
    ax.legend()

fig.tight_layout()

fig.savefig(
    output_dir / "subset_comparison.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 11. 绘制SNR热力图
# =====================================

heatmap = valid.pivot_table(
    index="Audio",
    columns="Alpha",
    values="SNR"
)

heatmap = heatmap.reindex(
    index=manifest["Audio"].tolist(),
    columns=alpha_values
)

fig, ax = plt.subplots(
    figsize=(14, 11)
)

im = ax.imshow(
    heatmap.values,
    aspect="auto",
    cmap="RdYlGn",
    vmin=10,
    vmax=30
)

ax.set_xticks(
    range(len(alpha_values))
)

ax.set_xticklabels(
    alpha_values
)

ax.set_yticks(
    range(len(heatmap.index))
)

ax.set_yticklabels(
    heatmap.index
)

ax.set_xlabel("Alpha")
ax.set_ylabel("Audio")
ax.set_title("SQAM Audio SNR Heatmap")

for i in range(len(heatmap.index)):

    for j in range(len(alpha_values)):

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
    im,
    ax=ax,
    label="SNR (dB)"
)

fig.tight_layout()

fig.savefig(
    output_dir / "snr_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 12. 绘制RMS与嵌入误差关系
# =====================================

baseline_alpha = valid[
    valid["Alpha"] == 1.0
].copy()

fig, axes = plt.subplots(
    1, 2, figsize=(13, 5)
)

axes[0].scatter(
    baseline_alpha["OriginalRMS"],
    baseline_alpha["SNR"]
)

axes[0].set_xlabel("Original Audio RMS")
axes[0].set_ylabel("SNR (dB)")
axes[0].set_title("RMS vs SNR at Alpha=1")

axes[1].scatter(
    baseline_alpha["OriginalRMS"],
    baseline_alpha["EmbeddingErrorRMS"]
)

axes[1].set_xlabel("Original Audio RMS")

axes[1].set_ylabel(
    "Embedding Error RMS"
)

axes[1].set_title(
    "Original RMS vs Embedding Error"
)

for ax in axes:
    ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    output_dir / "rms_analysis.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 13. 绘制每段音频最佳SNR
# =====================================

best_valid = best_df[
    best_df["Status"] == "Completed"
].copy()

if not best_valid.empty:

    comparison = baseline_alpha[
        ["Audio", "SNR"]
    ].merge(
        best_valid[
            ["Audio", "BestAlpha", "BestSNR"]
        ],
        on="Audio",
        how="inner"
    )

    comparison["SNRImprovement"] = (
        comparison["BestSNR"]
        - comparison["SNR"]
    )

    comparison.to_csv(
        output_dir / "best_alpha_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    positions = np.arange(
        len(comparison)
    )

    fig, ax = plt.subplots(
        figsize=(15, 6)
    )

    ax.bar(
        positions - 0.2,
        comparison["SNR"],
        width=0.4,
        label="Fixed Alpha=1"
    )

    ax.bar(
        positions + 0.2,
        comparison["BestSNR"],
        width=0.4,
        label="Best Tested Alpha"
    )

    ax.axhline(
        20,
        linestyle="--",
        label="20 dB Reference"
    )

    ax.set_xticks(
        positions,
        comparison["Audio"],
        rotation=45
    )

    ax.set_ylabel("SNR (dB)")

    ax.set_title(
        "Fixed Alpha vs Best Tested Alpha"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "best_alpha_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )


# =====================================
# 14. 典型水印恢复图
# =====================================

selected_audio = [
    "s12.wav",
    "s49.wav",
    "s59.wav",
    "s64.wav"
]

selected_alpha = [
    0.01, 0.1, 0.5,
    1.0, 2.0, 3.0
]

fig, axes = plt.subplots(
    len(selected_audio),
    len(selected_alpha),
    figsize=(16, 11)
)

for i, filename in enumerate(
        selected_audio):

    for j, alpha in enumerate(
            selected_alpha):

        ax = axes[i, j]

        image = images.get(
            (filename, alpha)
        )

        if image is not None:

            ax.imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=255
            )

        ax.set_title(
            f"{filename}, a={alpha}",
            fontsize=9
        )

        ax.axis("off")

fig.tight_layout()

fig.savefig(
    output_dir / "alpha_watermarks.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 15. 输出最终实验结果
# =====================================

print("\n" + "=" * 70)
print("SQAM Alpha实验总体汇总")
print("=" * 70)

print(
    summary.to_string(index=False)
)

print("\n语音与扩展子集汇总：")

print(
    subset_summary.to_string(index=False)
)

print("\n每段音频最佳Alpha：")

print(
    best_df.to_string(index=False)
)

print("\n计划实验组数：", total_cases)
print("正常完成组数：", len(valid))
print("异常组数：", total_cases - len(valid))

print(
    "精确恢复总组数：",
    int(valid["ExactRecovery"].sum())
)

print(
    "综合质量条件通过组数：",
    int(valid["QualityPass"].sum())
)

if not best_valid.empty:

    print(
        "存在合格Alpha的音频数量：",
        len(best_valid)
    )

    print(
        "优化后达到20dB的音频数量：",
        int(best_valid["QualityPass"].sum()),
        "/ 20"
    )

    print(
        "优化后平均SNR：",
        best_valid["BestSNR"].mean()
    )

print(
    "结果保存位置：",
    output_dir
)

print("SQAM Alpha实验全部运行结束！")

plt.show()
