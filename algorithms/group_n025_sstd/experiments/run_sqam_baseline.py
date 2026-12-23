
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
from src.extraction import extract_single_share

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
    ROOT / "results" / "sqam_baseline"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

manifest_path = (
    ROOT / "results" / "sqam_dataset"
    / "dataset_manifest.csv"
)

manifest = pd.read_csv(manifest_path)

manifest = manifest[
    manifest["Status"] == "Completed"
].copy()

assert len(manifest) == 20


# =====================================
# 2. 固定参数
# =====================================

alpha = 1.0

k, n = 2, 4

key1, key2 = 173, 91

seed = 42

watermark = np.array(
    Image.open(
        ROOT / "data" / "watermarks"
        / "cameraman_64.png"
    ).convert("L")
)

assert watermark.shape == (64, 64)

Image.fromarray(watermark).save(
    output_dir / "original_watermark.png"
)

# 生成参考秘密共享份额

original_shares = split_secret(
    encrypt(
        watermark,
        key1,
        key2
    ),
    k=k,
    n=n,
    seed=seed
)


# =====================================
# 3. 初始化记录
# =====================================

records = []
images = {}
errors = []

print("=" * 65)
print("SQAM 真实音频无攻击闭环实验")
print("=" * 65)

print("实验音频数量：", len(manifest))
print("水印尺寸：", watermark.shape)
print("Alpha：", alpha)
print("秘密共享门限：", (k, n))


# =====================================
# 4. 逐段真实音频开展实验
# =====================================

for index, item in enumerate(
        manifest.itertuples(index=False),
        start=1):

    filename = item.Audio
    category = item.Category
    subset = item.Subset

    path = input_dir / filename

    case_dir = output_dir / path.stem

    case_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "-" * 65)

    print(
        f"[{index}/20]",
        filename,
        category
    )

    try:

        # -----------------------------
        # 4.1 读取原始音频
        # -----------------------------

        audio, sr = sf.read(path)

        assert sr == 44100
        assert audio.ndim == 1
        assert len(audio) == 441000

        original_peak = float(
            np.max(np.abs(audio))
        )

        original_rms = float(
            np.sqrt(np.mean(audio ** 2))
        )

        # -----------------------------
        # 4.2 嵌入水印
        # -----------------------------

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

        if marked.shape != audio.shape:
            raise ValueError("嵌入后音频尺寸变化")

        if not np.all(np.isfinite(marked)):
            raise ValueError("带水印音频存在非法数值")

        marked_peak = float(
            np.max(np.abs(marked))
        )

        clipped_samples = int(
            np.count_nonzero(
                (marked < -1.0)
                | (marked > 32767 / 32768)
            )
        )

        # -----------------------------
        # 4.3 保存辅助参数
        # -----------------------------

        key_path = case_dir / "metadata.npz"

        save_metadata(
            key_path,
            metadata
        )

        loaded_meta = load_metadata(
            key_path
        )

        # -----------------------------
        # 4.4 保存两种音频格式
        # -----------------------------

        float_path = (
            case_dir / "watermarked_float.wav"
        )

        pcm_path = (
            case_dir / "watermarked_pcm16.wav"
        )

        sf.write(
            float_path,
            marked,
            sr,
            subtype="FLOAT"
        )

        sf.write(
            pcm_path,
            marked,
            sr,
            subtype="PCM_16"
        )

        float_audio, float_sr = sf.read(
            float_path
        )

        pcm_audio, pcm_sr = sf.read(
            pcm_path
        )

        assert float_sr == sr
        assert pcm_sr == sr

        cases = [
            ("Memory", marked, metadata),
            ("FLOAT", float_audio, loaded_meta),
            ("PCM16", pcm_audio, loaded_meta)
        ]

        print("原始峰值：", original_peak)
        print("原始RMS：", original_rms)
        print("嵌入后峰值：", marked_peak)
        print("潜在削波点数：", clipped_samples)

        # -----------------------------
        # 4.5 三种方式分别提取
        # -----------------------------

        for mode, stored, current_meta in cases:

            try:

                start = perf_counter()

                recovered, details = extract_watermark(
                    stored,
                    current_meta,
                    selected_indices=[1, 2],
                    return_details=True
                )

                extraction_time = (
                    perf_counter() - start
                )

                metrics = evaluate(
                    audio,
                    stored,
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

                # 分析4张份额最大误差

                share_errors = []
                share_accuracies = []

                for i, segment in enumerate(
                        current_meta["segments"]):

                    left = segment["start"]
                    right = segment["end"]

                    recovered_float = (
                        extract_single_share(
                            stored[left:right],
                            segment,
                            return_float=True
                        )
                    )

                    error = np.abs(
                        recovered_float
                        - original_shares[i].astype(
                            np.float64
                        )
                    )

                    share_errors.append(
                        float(np.max(error))
                    )

                    rounded = np.clip(
                        np.rint(recovered_float),
                        0,
                        256
                    ).astype(np.uint16)

                    share_accuracies.append(
                        float(np.mean(
                            rounded
                            == original_shares[i]
                        ))
                    )

                record = {
                    "Audio": filename,
                    "Category": category,
                    "Subset": subset,
                    "Mode": mode,
                    "Alpha": alpha,

                    **metrics,

                    "OriginalPeak": original_peak,
                    "OriginalRMS": original_rms,
                    "MarkedPeak": marked_peak,

                    "PotentialClippedSamples":
                        clipped_samples,

                    "MaxShareError":
                        max(share_errors),

                    "MeanShareAccuracy":
                        np.mean(share_accuracies),

                    "InvalidPixels":
                        details["invalid_pixel_count"],

                    "MetadataBytes":
                        key_path.stat().st_size,

                    "EmbeddingTime":
                        embedding_time,

                    "ExtractionTime":
                        extraction_time,

                    "ExactRecovery": exact,
                    "Status": "Completed"
                }

                records.append(record)

                Image.fromarray(recovered).save(
                    case_dir
                    / f"recovered_{mode}.png"
                )

                if mode == "PCM16":

                    images[filename] = (
                        recovered.copy()
                    )

                print(
                    mode,
                    "SNR =", round(metrics["SNR"], 4),
                    "BER =", metrics["BER"],
                    "NC =", round(metrics["NC"], 6),
                    "Exact =", exact
                )

                print(
                    "最大份额误差：",
                    max(share_errors)
                )

            except Exception as error:

                print(
                    mode,
                    "提取异常：", error
                )

                records.append({
                    "Audio": filename,
                    "Category": category,
                    "Subset": subset,
                    "Mode": mode,
                    "Status": "Error",
                    "ErrorMessage": str(error)
                })

                errors.append({
                    "Audio": filename,
                    "Mode": mode,
                    "ErrorMessage": str(error)
                })

    except Exception as error:

        print("本段音频运行异常：", error)

        errors.append({
            "Audio": filename,
            "Mode": "Embedding",
            "ErrorMessage": str(error)
        })

        for mode in ["Memory", "FLOAT", "PCM16"]:

            records.append({
                "Audio": filename,
                "Category": category,
                "Subset": subset,
                "Mode": mode,
                "Status": "Error",
                "ErrorMessage": str(error)
            })

    # 每完成一段就保存结果

    pd.DataFrame(records).to_csv(
        output_dir / "baseline_results.csv",
        index=False,
        encoding="utf-8-sig"
    )


# =====================================
# 5. 保存完整实验结果
# =====================================

df = pd.DataFrame(records)

df.to_csv(
    output_dir / "baseline_results.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    errors,
    columns=[
        "Audio", "Mode", "ErrorMessage"
    ]
).to_csv(
    output_dir / "errors.csv",
    index=False,
    encoding="utf-8-sig"
)

valid = df[
    df["Status"] == "Completed"
].copy()

if valid.empty:
    raise RuntimeError("没有正常完成的实验")

pcm = valid[
    valid["Mode"] == "PCM16"
].copy()


# =====================================
# 6. 总体分类汇总
# =====================================

summary = valid.groupby(
    "Mode",
    as_index=False
).agg(
    MeanSNR=("SNR", "mean"),
    StdSNR=("SNR", "std"),
    MeanBER=("BER", "mean"),
    MeanNC=("NC", "mean"),
    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),
    CompletedCases=("Audio", "count")
)

summary.to_csv(
    output_dir / "baseline_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 7. 按音频类别统计
# =====================================

category_summary = valid.groupby(
    ["Category", "Mode"],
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
# 8. 单独统计6段语音与14段扩展音频
# =====================================

subset_summary = valid.groupby(
    ["Subset", "Mode"],
    as_index=False
).agg(
    MeanSNR=("SNR", "mean"),
    StdSNR=("SNR", "std"),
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
# 9. 绘制20段真实音频性能
# =====================================

if not pcm.empty:

    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 10)
    )

    axes[0, 0].bar(
        pcm["Audio"],
        pcm["SNR"]
    )

    axes[0, 0].axhline(
        20,
        linestyle="--",
        label="20 dB Reference"
    )

    axes[0, 0].set_title("PCM16 SNR")
    axes[0, 0].set_ylabel("dB")
    axes[0, 0].legend()

    axes[0, 1].bar(
        pcm["Audio"],
        pcm["BER"]
    )

    axes[0, 1].set_title("PCM16 BER")

    axes[1, 0].bar(
        pcm["Audio"],
        pcm["NC"]
    )

    axes[1, 0].set_title("PCM16 NC")

    axes[1, 1].bar(
        pcm["Audio"],
        np.maximum(
            pcm["MaxShareError"],
            1e-16
        )
    )

    axes[1, 1].set_yscale("log")

    axes[1, 1].axhline(
        0.5,
        linestyle="--",
        label="0.5 Reference"
    )

    axes[1, 1].set_title(
        "Maximum Share Error"
    )

    axes[1, 1].legend()

    for ax in axes.ravel():

        ax.tick_params(
            axis="x",
            labelrotation=45
        )

        ax.grid(
            axis="y",
            alpha=0.3
        )

    fig.tight_layout()

    fig.savefig(
        output_dir / "baseline_metrics.png",
        dpi=300,
        bbox_inches="tight"
    )


# =====================================
# 10. 绘制20张恢复水印
# =====================================

fig, axes = plt.subplots(
    4, 5, figsize=(15, 12)
)

for ax, item in zip(
        axes.ravel(),
        manifest.itertuples(index=False)):

    filename = item.Audio

    if filename in images:

        ax.imshow(
            images[filename],
            cmap="gray",
            vmin=0,
            vmax=255
        )

        row = pcm[
            pcm["Audio"] == filename
        ].iloc[0]

        ax.set_title(
            f"{filename}\n"
            f"BER={row['BER']:.5f}",
            fontsize=10
        )

    else:

        ax.text(
            0.5,
            0.5,
            "No Result",
            ha="center",
            va="center",
            transform=ax.transAxes
        )

        ax.set_title(filename)

    ax.axis("off")

fig.tight_layout()

fig.savefig(
    output_dir / "baseline_watermarks.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 11. 输出最终实验结果
# =====================================

print("\n" + "=" * 65)
print("SQAM 真实音频基准实验结果")
print("=" * 65)

if not pcm.empty:

    print(
        pcm[[
            "Audio",
            "Category",
            "SNR",
            "BER",
            "NC",
            "MaxShareError",
            "PotentialClippedSamples",
            "ExactRecovery"
        ]].to_string(index=False)
    )

print("\n三种恢复模式汇总：")
print(summary.to_string(index=False))

print("\n语音子集与扩展子集对比：")
print(subset_summary.to_string(index=False))

print("\n各类别汇总：")
print(category_summary.to_string(index=False))

print("\n计划实验记录：60")
print("正常实验记录：", len(valid))
print("异常实验记录：", 60 - len(valid))

print(
    "PCM16精确恢复数量：",
    int(pcm["ExactRecovery"].sum())
    if not pcm.empty else 0,
    "/ 20"
)

print(
    "PCM16达到20dB数量：",
    int((pcm["SNR"] >= 20).sum())
    if not pcm.empty else 0,
    "/ 20"
)

print("结果保存位置：", output_dir)

print("SQAM基准实验运行结束！")

plt.show()
