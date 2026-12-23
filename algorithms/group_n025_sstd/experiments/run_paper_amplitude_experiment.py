
from pathlib import Path
from io import BytesIO
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image

from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.metadata import save_metadata, load_metadata
from src.metrics import evaluate, snr


# ==========================================
# 1. 实验参数
# ==========================================

SR = 44100

AUDIOS = [
    "s49.wav",
    "s59.wav",
    "s64.wav"
]

ALPHAS = [0.5, 1.0]

SCALES = [
    1.0,
    2.0,
    4.0,
    8.0,
    16.0,
    32768.0
]

FORMATS = ["FLOAT", "PCM_16"]

K, N = 4, 8

KEY1 = 173
KEY2 = 91
SEED = 42

PAPER_SNR = {
    0.5: 34.17513,
    1.0: 30.20178
}

INPUT_DIR = (
    ROOT / "data" / "audio"
    / "sqam_processed" / "10s_raw"
)

OUTPUT_DIR = (
    ROOT / "results"
    / "paper_amplitude_experiment"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

watermark = np.array(
    Image.open(
        ROOT / "data" / "watermarks"
        / "cameraman_64.png"
    ).convert("L"),
    dtype=np.uint8
)

assert watermark.shape == (64, 64)


# ==========================================
# 2. WAV读写
# ==========================================

def roundtrip(audio, subtype):

    buffer = BytesIO()

    sf.write(
        buffer,
        audio,
        SR,
        format="WAV",
        subtype=subtype
    )

    buffer.seek(0)

    received, sr = sf.read(
        buffer,
        dtype="float64"
    )

    assert sr == SR

    return received


def rms(audio):

    return float(
        np.sqrt(
            np.mean(audio ** 2)
        )
    )


# ==========================================
# 3. 调用原始算法
# ==========================================

def embed(audio, alpha):

    return embed_watermark(
        audio,
        watermark,
        alpha=alpha,
        k=K,
        n=N,
        key1=KEY1,
        key2=KEY2,
        seed=SEED
    )


def recover(audio, metadata):

    return extract_watermark(
        audio,
        metadata,
        selected_indices=list(
            range(1, K + 1)
        )
    )


# ==========================================
# 4. 初始化实验
# ==========================================

records = []
equivalence_records = []
errors = []

planned = (
    len(AUDIOS)
    * len(ALPHAS)
    * len(SCALES)
)

index = 0

print("=" * 65)
print("R11-C2 amplitude scale experiment")
print("=" * 65)

print("Planned configurations:", planned)

print(
    "Planned extraction records:",
    planned * len(FORMATS)
)


# ==========================================
# 5. 主实验
# ==========================================

with tempfile.TemporaryDirectory() as folder:

    metadata_path = (
        Path(folder) / "metadata.npz"
    )

    for audio_name in AUDIOS:

        original, sr = sf.read(
            INPUT_DIR / audio_name,
            dtype="float64"
        )

        assert sr == SR
        assert original.ndim == 1
        assert len(original) == 441000

        print("\nAudio:", audio_name)

        print(
            "Original peak:",
            np.max(np.abs(original))
        )

        print(
            "Original RMS:",
            rms(original)
        )

        for alpha in ALPHAS:

            for scale in SCALES:

                index += 1

                base = {
                    "Audio": audio_name,
                    "Alpha": alpha,
                    "Scale": scale,

                    "EffectiveAlpha":
                        alpha / scale,

                    "OriginalPeak":
                        float(
                            np.max(
                                np.abs(original)
                            )
                        ),

                    "OriginalRMS":
                        rms(original)
                }

                print(
                    f"\n[{index}/{planned}]",
                    audio_name,
                    "Alpha=", alpha,
                    "Scale=", scale
                )

                try:

                    # --------------------------
                    # 5.1 计算域幅值缩放
                    # --------------------------

                    scaled_audio = (
                        original * scale
                    )

                    marked_scaled, metadata = (
                        embed(
                            scaled_audio,
                            alpha
                        )
                    )

                    # 恢复正常播放尺度
                    marked = (
                        marked_scaled / scale
                    )

                    clip_count = int(
                        np.count_nonzero(
                            (marked < -1.0)
                            | (
                                marked
                                > 32767 / 32768
                            )
                        )
                    )

                    # 保存并重新读取辅助参数

                    save_metadata(
                        metadata_path,
                        metadata
                    )

                    metadata = load_metadata(
                        metadata_path
                    )

                except Exception as error:

                    errors.append({
                        **base,
                        "Stage": "Embedding",
                        "Error": str(error),
                        "Traceback":
                            traceback.format_exc()
                    })

                    print(
                        "Embedding error:",
                        error
                    )

                    continue

                # ------------------------------
                # 5.2 等效Alpha数学对照
                # ------------------------------

                try:

                    equivalent_marked, _ = embed(
                        original,
                        alpha / scale
                    )

                    difference = (
                        marked
                        - equivalent_marked
                    )

                    equivalence_records.append({
                        **base,

                        "ScaledMethodSNR":
                            snr(original, marked),

                        "EquivalentAlphaSNR":
                            snr(
                                original,
                                equivalent_marked
                            ),

                        "MaxAbsDifference":
                            float(
                                np.max(
                                    np.abs(difference)
                                )
                            ),

                        "RMSEDifference":
                            rms(difference)
                    })

                except Exception as error:

                    errors.append({
                        **base,
                        "Stage": "Equivalence",
                        "Error": str(error),
                        "Traceback":
                            traceback.format_exc()
                    })

                    print(
                        "Equivalence error:",
                        error
                    )

                # ------------------------------
                # 5.3 两种文件格式对照
                # ------------------------------

                for subtype in FORMATS:

                    try:

                        received = roundtrip(
                            marked,
                            subtype
                        )

                        # 提取前恢复计算域尺度

                        extraction_audio = (
                            received * scale
                        )

                        recovered = recover(
                            extraction_audio,
                            metadata
                        )

                        metrics = evaluate(
                            original,
                            received,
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

                        actual_clip = (
                            clip_count
                            if subtype == "PCM_16"
                            else 0
                        )

                        quality = bool(
                            metrics["SNR"] >= 20
                            and exact
                            and clip_count == 0
                        )

                        records.append({
                            **base,
                            **metrics,

                            "Format": subtype,

                            "ExactRecovery":
                                exact,

                            "PotentialClippedSamples":
                                clip_count,

                            "PCM16ClippedSamples":
                                actual_clip,

                            "QualityPass":
                                quality,

                            "MetadataBytes":
                                metadata_path.stat()
                                .st_size,

                            "RoundtripRMSE":
                                rms(
                                    received - marked
                                ),

                            "PaperSNR":
                                PAPER_SNR[alpha],

                            "SNRDifference":
                                metrics["SNR"]
                                - PAPER_SNR[alpha]
                        })

                        print(
                            subtype,
                            f"SNR={metrics['SNR']:.6f}",
                            f"BER={metrics['BER']:.8f}",
                            "Exact=", exact,
                            "Clip=", actual_clip
                        )

                    except Exception as error:

                        errors.append({
                            **base,
                            "Stage": subtype,
                            "Error": str(error),
                            "Traceback":
                                traceback.format_exc()
                        })

                        print(
                            subtype,
                            "Error:", error
                        )

                # 阶段性保存实验结果

                pd.DataFrame(records).to_csv(
                    OUTPUT_DIR
                    / "amplitude_results.csv",
                    index=False,
                    encoding="utf-8-sig"
                )


# ==========================================
# 6. 保存完整实验结果
# ==========================================

df = pd.DataFrame(records)

equivalence = pd.DataFrame(
    equivalence_records
)

error_df = pd.DataFrame(
    errors,
    columns=[
        "Audio",
        "Alpha",
        "Scale",
        "EffectiveAlpha",
        "OriginalPeak",
        "OriginalRMS",
        "Stage",
        "Error",
        "Traceback"
    ]
)

df.to_csv(
    OUTPUT_DIR / "amplitude_results.csv",
    index=False,
    encoding="utf-8-sig"
)

equivalence.to_csv(
    OUTPUT_DIR / "equivalence_results.csv",
    index=False,
    encoding="utf-8-sig"
)

error_df.to_csv(
    OUTPUT_DIR / "errors.csv",
    index=False,
    encoding="utf-8-sig"
)

if df.empty:

    raise RuntimeError(
        "No completed extraction records."
    )


# ==========================================
# 7. 汇总不同幅值尺度的结果
# ==========================================

summary = df.groupby(
    [
        "Alpha",
        "Scale",
        "EffectiveAlpha",
        "Format"
    ],
    as_index=False
).agg(
    MeanSNR=("SNR", "mean"),
    MeanBER=("BER", "mean"),
    MeanNC=("NC", "mean"),

    ExactRate=(
        "ExactRecovery", "mean"
    ),

    QualityRate=(
        "QualityPass", "mean"
    ),

    MeanCapacity=(
        "Capacity", "mean"
    ),

    MeanRoundtripRMSE=(
        "RoundtripRMSE", "mean"
    ),

    MeanMetadataBytes=(
        "MetadataBytes", "mean"
    ),

    Cases=("Audio", "count")
)

summary["PaperSNR"] = (
    summary["Alpha"].map(PAPER_SNR)
)

summary["SNRDifference"] = (
    summary["MeanSNR"]
    - summary["PaperSNR"]
)

summary.to_csv(
    OUTPUT_DIR / "amplitude_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 8. 等效Alpha对照汇总
# ==========================================

if not equivalence.empty:

    equivalence_summary = (
        equivalence.groupby(
            ["Alpha", "Scale"],
            as_index=False
        ).agg(
            MaxWaveformDifference=(
                "MaxAbsDifference", "max"
            ),

            MeanRMSEDifference=(
                "RMSEDifference", "mean"
            ),

            MeanScaledSNR=(
                "ScaledMethodSNR", "mean"
            ),

            MeanEquivalentSNR=(
                "EquivalentAlphaSNR", "mean"
            ),

            Cases=("Audio", "count")
        )
    )

    equivalence_summary.to_csv(
        OUTPUT_DIR
        / "equivalence_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

else:

    equivalence_summary = pd.DataFrame()


# ==========================================
# 9. 绘制SNR对比图
# ==========================================

positions = np.arange(len(SCALES))

scale_labels = [
    f"{s:g}" for s in SCALES
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

for ax, alpha in zip(axes, ALPHAS):

    for subtype in FORMATS:

        part = summary[
            (summary["Alpha"] == alpha)
            & (summary["Format"] == subtype)
        ].set_index("Scale").reindex(SCALES)

        ax.plot(
            positions,
            part["MeanSNR"],
            marker="o",
            label=subtype
        )

    ax.axhline(
        PAPER_SNR[alpha],
        linestyle="--",
        color="gray",
        label="Paper reference"
    )

    ax.axhline(
        20,
        linestyle=":",
        color="black",
        label="20 dB threshold"
    )

    ax.set_xticks(
        positions,
        scale_labels
    )

    ax.set_title(f"Alpha={alpha}")
    ax.set_xlabel("Amplitude Scale")
    ax.set_ylabel("Mean SNR (dB)")
    ax.grid(alpha=0.3)
    ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR
    / "amplitude_snr_comparison.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# 10. 绘制BER对比图
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

for ax, alpha in zip(axes, ALPHAS):

    for subtype in FORMATS:

        part = summary[
            (summary["Alpha"] == alpha)
            & (summary["Format"] == subtype)
        ].set_index("Scale").reindex(SCALES)

        ax.plot(
            positions,
            part["MeanBER"],
            marker="o",
            label=subtype
        )

    ax.set_xticks(
        positions,
        scale_labels
    )

    ax.set_title(f"Alpha={alpha}")
    ax.set_xlabel("Amplitude Scale")
    ax.set_ylabel("Mean BER")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR
    / "amplitude_ber_comparison.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# 11. 精确恢复率
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

for ax, alpha in zip(axes, ALPHAS):

    for j, subtype in enumerate(FORMATS):

        part = summary[
            (summary["Alpha"] == alpha)
            & (summary["Format"] == subtype)
        ].set_index("Scale").reindex(SCALES)

        ax.bar(
            positions + (j - 0.5) * 0.35,
            part["ExactRate"],
            width=0.35,
            label=subtype
        )

    ax.set_xticks(
        positions,
        scale_labels
    )

    ax.set_title(f"Alpha={alpha}")
    ax.set_xlabel("Amplitude Scale")
    ax.set_ylabel("Exact Recovery Rate")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR
    / "amplitude_exact_recovery.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# 12. 等效Alpha对照图
# ==========================================

if not equivalence.empty:

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    for ax, alpha in zip(
        axes, ALPHAS
    ):

        part = equivalence_summary[
            equivalence_summary["Alpha"]
            == alpha
        ].set_index("Scale").reindex(SCALES)

        ax.plot(
            positions,
            part["MeanScaledSNR"],
            marker="o",
            label="Scaled amplitude"
        )

        ax.plot(
            positions,
            part["MeanEquivalentSNR"],
            marker="x",
            linestyle="--",
            label="Equivalent alpha"
        )

        ax.set_xticks(
            positions,
            scale_labels
        )

        ax.set_title(f"Alpha={alpha}")
        ax.set_xlabel("Amplitude Scale")
        ax.set_ylabel("Mean SNR (dB)")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "equivalent_alpha_comparison.png",
        dpi=300
    )

    plt.close(fig)


# ==========================================
# 13. 最终统计
# ==========================================

print("\n" + "=" * 70)
print("Amplitude experiment summary")
print("=" * 70)

print(
    summary.to_string(index=False)
)

print("\nEquivalent alpha summary:")

print(
    equivalence_summary.to_string(
        index=False
    )
)

control = df[df["Scale"] == 1.0]

print("\nScale=1 control:")

print(
    "Exact recovery:",
    int(control["ExactRecovery"].sum()),
    "/",
    len(control)
)

print(
    "Planned configurations:",
    planned
)

print(
    "Extraction records:",
    len(df),
    "/",
    planned * len(FORMATS)
)

print(
    "Equivalence records:",
    len(equivalence),
    "/",
    planned
)

print("Errors:", len(errors))

if not equivalence.empty:

    print(
        "Maximum equivalent waveform difference:",
        equivalence["MaxAbsDifference"].max()
    )

print("Output:", OUTPUT_DIR)

print("R11-C2 completed.")
