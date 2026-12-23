
from pathlib import Path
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

from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.metadata import save_metadata, load_metadata
from src.metrics import evaluate

from src.gain_compensation import (
    rms as calculate_rms,
    compensate_gain
)


# ==========================================
# 1. 实验参数
# ==========================================

SR = 44100

ALPHAS = [0.25, 1.0]

GAINS = [
    0.25, 0.5, 0.8,
    1.0, 1.2, 1.5
]

FORMATS = ["FLOAT", "PCM_16"]

K, N = 2, 4

KEY1 = 173
KEY2 = 91
SEED = 42

INPUT_DIR = (
    ROOT / "data" / "audio"
    / "sqam_processed" / "10s_raw"
)

OUTPUT_DIR = (
    ROOT / "results"
    / "sqam_gain_compensation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXAMPLE_DIR = OUTPUT_DIR / "examples"
EXAMPLE_DIR.mkdir(exist_ok=True)

SELECTED_AUDIO = [
    "s49.wav",
    "s59.wav",
    "s64.wav"
]

watermark = np.array(
    Image.open(
        ROOT / "data" / "watermarks"
        / "cameraman_64.png"
    ).convert("L"),
    dtype=np.uint8
)

assert watermark.shape == (64, 64)

manifest = pd.read_csv(
    ROOT / "results" / "sqam_dataset"
    / "dataset_manifest.csv"
)

manifest = manifest[
    manifest["Status"] == "Completed"
].copy()

assert len(manifest) == 20


# ==========================================
# 2. 音频文件读写函数
# ==========================================

def audio_roundtrip(audio, subtype):

    buffer = BytesIO()

    sf.write(
        buffer,
        audio,
        SR,
        format="WAV",
        subtype=subtype
    )

    buffer.seek(0)

    output, sr = sf.read(
        buffer,
        dtype="float64"
    )

    assert sr == SR

    return output


# ==========================================
# 3. 水印提取与指标计算
# ==========================================

def recover_and_evaluate(
        original,
        audio,
        metadata):

    recovered, details = extract_watermark(
        audio,
        metadata,
        selected_indices=[1, 2],
        return_details=True
    )

    metrics = evaluate(
        original,
        audio,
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

    return recovered, metrics, exact


# ==========================================
# 4. 实验初始化
# ==========================================

records = []

total_cases = (
    len(manifest)
    * len(ALPHAS)
    * len(GAINS)
    * len(FORMATS)
    * 2
)

case_index = 0

print("=" * 65)
print("SS-TD真实音频RMS增益补偿改进实验")
print("=" * 65)

print("音频数量：", len(manifest))
print("Alpha：", ALPHAS)
print("增益系数：", GAINS)
print("音频格式：", FORMATS)
print("计划实验记录：", total_cases)


# ==========================================
# 5. 主实验
# ==========================================

with tempfile.TemporaryDirectory() as folder:

    meta_path = (
        Path(folder) / "metadata.npz"
    )

    for item in manifest.itertuples(
            index=False):

        original, sr = sf.read(
            INPUT_DIR / item.Audio,
            dtype="float64"
        )

        assert sr == SR
        assert original.ndim == 1
        assert len(original) == 441000

        for alpha in ALPHAS:

            print("\n" + "=" * 60)

            print(
                item.Audio,
                item.Category,
                "Alpha =", alpha
            )

            # ----------------------------------
            # 5.1 水印嵌入
            # ----------------------------------

            marked, metadata = embed_watermark(
                original,
                watermark,
                alpha=alpha,
                k=K,
                n=N,
                key1=KEY1,
                key2=KEY2,
                seed=SEED
            )

            save_metadata(
                meta_path,
                metadata
            )

            metadata = load_metadata(
                meta_path
            )

            # 使用与R6相同的PCM16基准

            baseline = audio_roundtrip(
                marked,
                "PCM_16"
            )

            # ----------------------------------
            # 5.2 无攻击恢复验证
            # ----------------------------------

            _, base_metrics, base_exact = (
                recover_and_evaluate(
                    original,
                    baseline,
                    metadata
                )
            )

            if not base_exact:

                raise RuntimeError(
                    f"{item.Audio} 无攻击恢复失败"
                )

            # 只记录一个参考RMS标量

            reference_rms = calculate_rms(
                baseline
            )

            # 模拟独立保存的参考参数
            rms_path = (
                Path(folder)
                / "reference_rms.npy"
            )

            np.save(
                rms_path,
                np.float64(reference_rms)
            )

            reference_rms = float(
                np.load(
                    rms_path,
                    allow_pickle=False
                ).item()
            )

            print(
                "参考RMS：",
                reference_rms
            )

            print(
                "无攻击SNR：",
                base_metrics["SNR"]
            )

            print("无攻击恢复：通过")

            # ----------------------------------
            # 5.3 不同增益及文件格式
            # ----------------------------------

            for gain in GAINS:

                raw_attacked = (
                    baseline * gain
                )

                potential_clipped = int(
                    np.count_nonzero(
                        (raw_attacked < -1.0)
                        | (
                            raw_attacked
                            > 32767 / 32768
                        )
                    )
                )

                for subtype in FORMATS:

                    # 两种方法使用完全相同的
                    # 攻击后音频，保证公平对照

                    attacked = audio_roundtrip(
                        raw_attacked,
                        subtype
                    )

                    corrected, estimated_gain = (
                        compensate_gain(
                            attacked,
                            reference_rms
                        )
                    )

                    gain_error = abs(
                        estimated_gain - gain
                    )

                    gain_relative_error = (
                        gain_error / gain
                    )

                    actual_clipped = (
                        potential_clipped
                        if subtype == "PCM_16"
                        else 0
                    )

                    for mode, received in [
                        ("Baseline", attacked),
                        ("Improved", corrected)
                    ]:

                        case_index += 1

                        base_record = {
                            "Audio": item.Audio,

                            "Category":
                                item.Category,

                            "Alpha": alpha,

                            "Format": subtype,

                            "TrueGain": gain,

                            "EstimatedGain":
                                estimated_gain
                                if mode == "Improved"
                                else np.nan,

                            "GainAbsError":
                                gain_error
                                if mode == "Improved"
                                else np.nan,

                            "GainRelativeError":
                                gain_relative_error
                                if mode == "Improved"
                                else np.nan,

                            "ReferenceRMS":
                                reference_rms,

                            "Mode": mode,

                            "PotentialClippedSamples":
                                potential_clipped,

                            "PCM16ClippedSamples":
                                actual_clipped,

                            "EmbeddingSNR":
                                base_metrics["SNR"]
                        }

                        print("\n" + "-" * 50)

                        print(
                            f"[{case_index}"
                            f"/{total_cases}]",
                            item.Audio,
                            alpha,
                            subtype,
                            gain,
                            mode
                        )

                        try:

                            recovered, metrics, exact = (
                                recover_and_evaluate(
                                    original,
                                    received,
                                    metadata
                                )
                            )

                            records.append({
                                **base_record,
                                **metrics,

                                "ExactRecovery": exact,

                                "Status": "Completed"
                            })

                            print(
                                "估计增益：",
                                estimated_gain
                            )

                            print(
                                "BER：",
                                metrics["BER"]
                            )

                            print(
                                "NC：",
                                metrics["NC"]
                            )

                            print(
                                "精确恢复：",
                                exact
                            )

                            print(
                                "PCM16潜在削波点：",
                                actual_clipped
                            )

                            # 保存代表性恢复结果

                            if (
                                item.Audio
                                in SELECTED_AUDIO

                                and subtype
                                == "PCM_16"

                                and gain
                                in [0.5, 1.5]
                            ):

                                filename = (
                                    f"{Path(item.Audio).stem}"
                                    f"_a{alpha}"
                                    f"_g{gain}"
                                    f"_{mode}.png"
                                )

                                Image.fromarray(
                                    recovered.astype(
                                        np.uint8
                                    )
                                ).save(
                                    EXAMPLE_DIR
                                    / filename
                                )

                        except Exception as error:

                            records.append({
                                **base_record,

                                "Status": "Error",

                                "ErrorMessage":
                                    str(error)
                            })

                            print(
                                "实验异常：",
                                error
                            )

            # 阶段性保存，防止中断丢失数据

            pd.DataFrame(
                records
            ).to_csv(
                OUTPUT_DIR / "gain_results.csv",
                index=False,
                encoding="utf-8-sig"
            )


# ==========================================
# 6. 保存完整实验结果
# ==========================================

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT_DIR / "gain_results.csv",
    index=False,
    encoding="utf-8-sig"
)

valid = df[
    df["Status"] == "Completed"
].copy()

errors = df[
    df["Status"] == "Error"
].copy()

errors.to_csv(
    OUTPUT_DIR / "errors.csv",
    index=False,
    encoding="utf-8-sig"
)

if valid.empty:

    raise RuntimeError(
        "没有正常完成的实验"
    )


# ==========================================
# 7. 不同增益条件汇总
# ==========================================

summary = valid.groupby(
    [
        "Alpha",
        "Format",
        "TrueGain",
        "Mode"
    ],
    as_index=False
).agg(
    MeanBER=("BER", "mean"),

    StdBER=("BER", "std"),

    MeanNC=("NC", "mean"),

    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),

    MeanGainError=(
        "GainAbsError", "mean"
    ),

    CompletedCases=(
        "Audio", "count"
    )
)

summary.to_csv(
    OUTPUT_DIR / "gain_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 8. 排除无攻击组的总体汇总
# ==========================================

attacked_df = valid[
    valid["TrueGain"] != 1.0
].copy()

overall = attacked_df.groupby(
    [
        "Alpha",
        "Format",
        "Mode"
    ],
    as_index=False
).agg(
    MeanBER=("BER", "mean"),

    MeanNC=("NC", "mean"),

    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),

    CompletedCases=(
        "Audio", "count"
    )
)

overall.to_csv(
    OUTPUT_DIR / "overall_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 9. 削波与非削波条件分析
# ==========================================

attacked_df["ClippingStatus"] = np.where(
    attacked_df["PCM16ClippedSamples"] > 0,
    "Clipped",
    "No Clipping"
)

clipping_summary = attacked_df.groupby(
    [
        "Alpha",
        "Format",
        "ClippingStatus",
        "Mode"
    ],
    as_index=False
).agg(
    MeanBER=("BER", "mean"),

    MeanNC=("NC", "mean"),

    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),

    CompletedCases=(
        "Audio", "count"
    )
)

clipping_summary.to_csv(
    OUTPUT_DIR / "clipping_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 10. 配对改进结果
# ==========================================

paired = attacked_df.pivot(
    index=[
        "Audio",
        "Category",
        "Alpha",
        "Format",
        "TrueGain"
    ],

    columns="Mode",

    values="BER"
).reset_index()

paired = paired.dropna(
    subset=["Baseline", "Improved"]
)

paired["BERReduction"] = (
    paired["Baseline"]
    - paired["Improved"]
)

paired.to_csv(
    OUTPUT_DIR / "paired_improvement.csv",
    index=False,
    encoding="utf-8-sig"
)

pair_summary = paired.groupby(
    ["Alpha", "Format"],
    as_index=False
).agg(
    BaselineBER=(
        "Baseline", "mean"
    ),

    ImprovedBER=(
        "Improved", "mean"
    ),

    MeanReduction=(
        "BERReduction", "mean"
    ),

    PairedCases=(
        "Audio", "count"
    )
)

pair_summary["RelativeReduction"] = (
    pair_summary["MeanReduction"]
    / pair_summary["BaselineBER"]
      .replace(0, np.nan)
)

pair_summary.to_csv(
    OUTPUT_DIR / "paired_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 11. BER对照图
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9)
)

for i, alpha in enumerate(ALPHAS):

    for j, subtype in enumerate(FORMATS):

        ax = axes[i, j]

        for mode in [
            "Baseline",
            "Improved"
        ]:

            part = summary[
                (summary["Alpha"] == alpha)
                & (
                    summary["Format"]
                    == subtype
                )
                & (
                    summary["Mode"]
                    == mode
                )
            ].sort_values("TrueGain")

            ax.plot(
                part["TrueGain"],
                part["MeanBER"],
                marker="o",
                label=mode
            )

        ax.set_title(
            f"Alpha={alpha}, {subtype}"
        )

        ax.set_xlabel("Gain")
        ax.set_ylabel("Mean BER")

        ax.set_ylim(0, 0.55)

        ax.set_xticks(GAINS)

        ax.grid(alpha=0.3)
        ax.legend()

fig.suptitle(
    "RMS Gain Compensation: BER Comparison"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "gain_ber_comparison.png",
    dpi=300
)


# ==========================================
# 12. 精确恢复率对照图
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9)
)

positions = np.arange(
    len(GAINS)
)

for i, alpha in enumerate(ALPHAS):

    for j, subtype in enumerate(FORMATS):

        ax = axes[i, j]

        for m, mode in enumerate([
            "Baseline",
            "Improved"
        ]):

            part = summary[
                (summary["Alpha"] == alpha)
                & (
                    summary["Format"]
                    == subtype
                )
                & (
                    summary["Mode"]
                    == mode
                )
            ].set_index(
                "TrueGain"
            ).reindex(GAINS)

            ax.bar(
                positions + (m - 0.5) * 0.36,

                part["ExactRecoveryRate"],

                width=0.36,

                label=mode
            )

        ax.set_title(
            f"Alpha={alpha}, {subtype}"
        )

        ax.set_xticks(
            positions,
            GAINS
        )

        ax.set_xlabel("Gain")

        ax.set_ylabel(
            "Exact Recovery Rate"
        )

        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR
    / "gain_exact_recovery_comparison.png",
    dpi=300
)


# ==========================================
# 13. 增益估计准确性
# ==========================================

improved = valid[
    valid["Mode"] == "Improved"
]

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

for ax, subtype in zip(
        axes, FORMATS):

    part = improved[
        improved["Format"] == subtype
    ]

    ax.scatter(
        part["TrueGain"],
        part["EstimatedGain"],
        alpha=0.45
    )

    ax.plot(
        [0.2, 1.55],
        [0.2, 1.55],
        linestyle="--",
        color="gray",
        label="Ideal Estimation"
    )

    ax.set_xlabel("True Gain")

    ax.set_ylabel("Estimated Gain")

    ax.set_title(subtype)

    ax.grid(alpha=0.3)
    ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "gain_estimation.png",
    dpi=300
)


# ==========================================
# 14. 削波与补偿后BER关系
# ==========================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)

for alpha in ALPHAS:

    part = improved[
        (improved["Alpha"] == alpha)
        & (
            improved["Format"]
            == "PCM_16"
        )
    ]

    ax.scatter(
        part["PCM16ClippedSamples"],
        part["BER"],
        alpha=0.6,
        label=f"Alpha={alpha}"
    )

ax.set_xscale(
    "symlog",
    linthresh=1
)

ax.set_xlabel(
    "Potential Clipped Samples"
)

ax.set_ylabel(
    "BER after Compensation"
)

ax.set_title(
    "Clipping Effect on Gain Compensation"
)

ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "clipping_vs_ber.png",
    dpi=300
)


# ==========================================
# 15. 最终结果汇总
# ==========================================

print("\n" + "=" * 70)

print("不同增益条件汇总")

print("=" * 70)

print(
    summary.to_string(index=False)
)

print("\n排除Gain=1.0后的总体结果：")

print(
    overall.to_string(index=False)
)

print("\n削波与非削波条件汇总：")

print(
    clipping_summary.to_string(
        index=False
    )
)

print("\n配对BER改善汇总：")

print(
    pair_summary.to_string(
        index=False
    )
)

control = valid[
    valid["TrueGain"] == 1.0
]

print("\n计划实验数量：", total_cases)

print("实际实验记录：", len(df))

print("正常实验数量：", len(valid))

print("异常实验数量：", len(errors))

print(
    "无攻击精确恢复数量：",
    int(
        control[
            "ExactRecovery"
        ].sum()
    ),
    "/",
    len(control)
)

print(
    "统计数量核对：",
    len(df) == total_cases
)

print(
    "实验结果保存位置：",
    OUTPUT_DIR
)

print(
    "\nR8真实音频增益补偿实验全部结束！"
)

plt.show()
