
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
from scipy.signal import butter, sosfiltfilt
from scipy.signal import welch

from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.metadata import save_metadata, load_metadata
from src.metrics import evaluate


# ==========================================
# 1. 路径与实验参数
# ==========================================

INPUT_DIR = (
    ROOT / "data" / "audio"
    / "sqam_processed" / "10s_raw"
)

OUTPUT_DIR = (
    ROOT / "results"
    / "frequency_analysis_experiment"
)

OUTPUT_DIR.mkdir(
    parents=True, exist_ok=True
)

EXAMPLE_DIR = OUTPUT_DIR / "examples"
EXAMPLE_DIR.mkdir(exist_ok=True)

SR = 44100

ALPHAS = [0.25, 1.0]

CUTOFFS = [4000, 8000, 12000, 16000]

K, N = 2, 4

KEY1 = 173
KEY2 = 91
SEED = 42

BANDS = [
    (0, 4000),
    (4000, 8000),
    (8000, 12000),
    (12000, 16000),
    (16000, 22050)
]

BAND_LABELS = [
    "0-4 kHz",
    "4-8 kHz",
    "8-12 kHz",
    "12-16 kHz",
    "16-22.05 kHz"
]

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
# 2. 基础函数
# ==========================================

def energy(signal):

    signal = np.asarray(
        signal, dtype=np.float64
    )

    return float(
        np.sum(signal ** 2)
    )


def energy_ratio(reference, processed):

    return energy(processed) / max(
        energy(reference), 1e-30
    )


def pcm16_roundtrip(audio):

    buffer = BytesIO()

    sf.write(
        buffer,
        audio,
        SR,
        format="WAV",
        subtype="PCM_16"
    )

    buffer.seek(0)

    result, sr = sf.read(
        buffer,
        dtype="float64"
    )

    assert sr == SR

    return result


def lowpass(audio, cutoff):

    sos = butter(
        6,
        cutoff,
        btype="lowpass",
        fs=SR,
        output="sos"
    )

    return sosfiltfilt(
        sos,
        audio
    )


# ==========================================
# 3. FFT分频段能量计算
# ==========================================

def band_energy_ratios(audio):

    audio = np.asarray(
        audio,
        dtype=np.float64
    )

    spectrum = np.fft.rfft(audio)

    frequencies = np.fft.rfftfreq(
        len(audio),
        d=1 / SR
    )

    power = np.abs(spectrum) ** 2

    # 单边频谱能量校正
    if len(audio) % 2 == 0:

        power[1:-1] *= 2

    else:

        power[1:] *= 2

    total_power = np.sum(power)

    ratios = []

    for index, (low, high) in enumerate(BANDS):

        if index == len(BANDS) - 1:

            mask = (
                (frequencies >= low)
                & (frequencies <= high)
            )

        else:

            mask = (
                (frequencies >= low)
                & (frequencies < high)
            )

        ratio = np.sum(
            power[mask]
        ) / max(total_power, 1e-30)

        ratios.append(float(ratio))

    return ratios


# ==========================================
# 4. 功率谱密度
# ==========================================

def calculate_psd(audio):

    frequencies, psd = welch(
        audio,
        fs=SR,
        nperseg=4096,
        noverlap=2048,
        scaling="density"
    )

    psd_db = 10 * np.log10(
        np.maximum(psd, 1e-20)
    )

    return frequencies, psd_db


def save_spectrum_plot(
        filename,
        alpha,
        original,
        marked,
        perturbation):

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    for signal, label in [
        (original, "Original Audio"),
        (marked, "Watermarked Audio"),
        (perturbation, "Watermark Perturbation")
    ]:

        frequencies, psd_db = calculate_psd(
            signal
        )

        ax.plot(
            frequencies / 1000,
            psd_db,
            label=label,
            linewidth=1
        )

    for cutoff in [4, 8, 12, 16]:

        ax.axvline(
            cutoff,
            color="gray",
            linestyle="--",
            alpha=0.5
        )

    ax.set_xlim(0, 22.05)

    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("PSD (dB/Hz)")

    ax.set_title(
        f"{filename}, Alpha={alpha}"
    )

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        EXAMPLE_DIR
        / (
            f"{Path(filename).stem}"
            f"_alpha_{alpha}_spectrum.png"
        ),
        dpi=300
    )

    plt.close(fig)


# ==========================================
# 5. 初始化实验
# ==========================================

band_records = []
filter_records = []
energy_records = []

total_cases = (
    len(manifest)
    * len(ALPHAS)
    * (1 + len(CUTOFFS) * 3)
)

case_index = 0

print("=" * 65)
print("SS-TD 音频水印频域失效机理实验")
print("=" * 65)

print("音频数量：", len(manifest))
print("Alpha列表：", ALPHAS)
print("低通截止频率：", CUTOFFS)
print("计划提取实验数量：", total_cases)


# ==========================================
# 6. 主实验
# ==========================================

with tempfile.TemporaryDirectory() as folder:

    meta_path = (
        Path(folder) / "metadata.npz"
    )

    for item in manifest.itertuples(index=False):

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
                "Alpha =", alpha
            )

            # ----------------------------------
            # 6.1 嵌入水印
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

            # 和R6保持相同的文件存储基准

            baseline = pcm16_roundtrip(
                marked
            )

            perturbation = (
                baseline - original
            )

            print(
                "原始音频能量：",
                energy(original)
            )

            print(
                "水印扰动能量：",
                energy(perturbation)
            )

            # ----------------------------------
            # 6.2 分频段能量统计
            # ----------------------------------

            for signal, signal_type in [
                (original, "Original"),
                (baseline, "Watermarked"),
                (
                    perturbation,
                    "Perturbation"
                )
            ]:

                ratios = band_energy_ratios(
                    signal
                )

                assert np.isclose(
                    sum(ratios),
                    1.0
                )

                for label, ratio in zip(
                        BAND_LABELS, ratios):

                    band_records.append({
                        "Audio": item.Audio,
                        "Category": item.Category,
                        "Alpha": alpha,
                        "SignalType": signal_type,
                        "Band": label,
                        "EnergyRatio": ratio
                    })

            ratios = band_energy_ratios(
                perturbation
            )

            high_frequency_ratio = sum(
                ratios[2:]
            )

            print(
                "水印扰动8kHz以上能量比例：",
                round(
                    high_frequency_ratio * 100,
                    4
                ),
                "%"
            )

            if item.Audio in SELECTED_AUDIO:

                save_spectrum_plot(
                    item.Audio,
                    alpha,
                    original,
                    baseline,
                    perturbation
                )

            # ----------------------------------
            # 6.3 无攻击对照
            # ----------------------------------

            cases = [{
                "Cutoff": 0,
                "Mode": "Baseline",
                "AudioData": baseline,
                "HostRetention": 1.0,
                "WatermarkRetention": 1.0
            }]

            # ----------------------------------
            # 6.4 低通控制变量实验
            # ----------------------------------

            for cutoff in CUTOFFS:

                filtered_host = lowpass(
                    original,
                    cutoff
                )

                filtered_perturbation = lowpass(
                    perturbation,
                    cutoff
                )

                filtered_full = lowpass(
                    baseline,
                    cutoff
                )

                # 验证线性滤波分解是否成立

                linear_error = float(
                    np.max(
                        np.abs(
                            filtered_full
                            - filtered_host
                            - filtered_perturbation
                        )
                    )
                )

                host_retention = energy_ratio(
                    original,
                    filtered_host
                )

                watermark_retention = energy_ratio(
                    perturbation,
                    filtered_perturbation
                )

                energy_records.append({
                    "Audio": item.Audio,
                    "Category": item.Category,
                    "Alpha": alpha,
                    "Cutoff": cutoff,
                    "HostRetention": host_retention,
                    "WatermarkRetention":
                        watermark_retention,
                    "LinearDecompositionError":
                        linear_error
                })

                # 正常低通攻击

                cases.append({
                    "Cutoff": cutoff,
                    "Mode": "Full Filter",
                    "AudioData": filtered_full,
                    "HostRetention":
                        host_retention,
                    "WatermarkRetention":
                        watermark_retention
                })

                # 只滤除水印扰动

                cases.append({
                    "Cutoff": cutoff,
                    "Mode": "Watermark Only",
                    "AudioData": (
                        original
                        + filtered_perturbation
                    ),
                    "HostRetention": 1.0,
                    "WatermarkRetention":
                        watermark_retention
                })

                # 只改变载体音频

                cases.append({
                    "Cutoff": cutoff,
                    "Mode": "Host Only",
                    "AudioData": (
                        filtered_host
                        + perturbation
                    ),
                    "HostRetention":
                        host_retention,
                    "WatermarkRetention": 1.0
                })

            # ----------------------------------
            # 6.5 统一水印提取
            # ----------------------------------

            for case in cases:

                case_index += 1

                mode = case["Mode"]
                cutoff = case["Cutoff"]

                raw = case["AudioData"]

                clipped_samples = int(
                    np.count_nonzero(
                        (raw < -1)
                        | (raw > 32767 / 32768)
                    )
                )

                base_record = {
                    "Audio": item.Audio,
                    "Category": item.Category,
                    "Alpha": alpha,
                    "Cutoff": cutoff,
                    "Mode": mode,
                    "HostRetention":
                        case["HostRetention"],
                    "WatermarkRetention":
                        case["WatermarkRetention"],
                    "PotentialClippedSamples":
                        clipped_samples
                }

                print("\n" + "-" * 55)

                print(
                    f"[{case_index}/{total_cases}]",
                    item.Audio,
                    alpha,
                    mode,
                    cutoff
                )

                try:

                    if mode == "Baseline":

                        processed = baseline.copy()

                    else:

                        processed = (
                            pcm16_roundtrip(raw)
                        )

                    recovered, details = (
                        extract_watermark(
                            processed,
                            metadata,
                            selected_indices=[1, 2],
                            return_details=True
                        )
                    )

                    metrics = evaluate(
                        original,
                        processed,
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

                    filter_records.append({
                        **base_record,
                        **metrics,
                        "ExactRecovery": exact,
                        "InvalidPixels":
                            details[
                                "invalid_pixel_count"
                            ],
                        "Status": "Completed"
                    })

                    print(
                        "载体能量保留率：",
                        case["HostRetention"]
                    )

                    print(
                        "水印能量保留率：",
                        case["WatermarkRetention"]
                    )

                    print("BER：", metrics["BER"])
                    print("NC：", metrics["NC"])

                    print(
                        "精确恢复：",
                        exact
                    )

                    print(
                        "潜在削波点：",
                        clipped_samples
                    )

                    if (
                        item.Audio in SELECTED_AUDIO
                        and cutoff in [0, 8000]
                    ):

                        name = mode.replace(
                            " ", "_"
                        )

                        Image.fromarray(
                            recovered.astype(
                                np.uint8
                            )
                        ).save(
                            EXAMPLE_DIR
                            / (
                                f"{Path(item.Audio).stem}"
                                f"_a{alpha}"
                                f"_{name}"
                                f"_{cutoff}.png"
                            )
                        )

                except Exception as error:

                    filter_records.append({
                        **base_record,
                        "Status": "Error",
                        "ErrorMessage": str(error)
                    })

                    print(
                        "实验异常：",
                        error
                    )

            # 阶段性保存

            pd.DataFrame(
                filter_records
            ).to_csv(
                OUTPUT_DIR / "filter_results.csv",
                index=False,
                encoding="utf-8-sig"
            )


# ==========================================
# 7. 保存完整数据
# ==========================================

band_df = pd.DataFrame(
    band_records
)

filter_df = pd.DataFrame(
    filter_records
)

energy_df = pd.DataFrame(
    energy_records
)

band_df.to_csv(
    OUTPUT_DIR / "band_energy_results.csv",
    index=False,
    encoding="utf-8-sig"
)

filter_df.to_csv(
    OUTPUT_DIR / "filter_results.csv",
    index=False,
    encoding="utf-8-sig"
)

energy_df.to_csv(
    OUTPUT_DIR / "filter_energy_results.csv",
    index=False,
    encoding="utf-8-sig"
)

valid = filter_df[
    filter_df["Status"] == "Completed"
].copy()

errors = filter_df[
    filter_df["Status"] == "Error"
].copy()

errors.to_csv(
    OUTPUT_DIR / "errors.csv",
    index=False,
    encoding="utf-8-sig"
)

if valid.empty:

    raise RuntimeError(
        "没有成功完成的实验"
    )


# ==========================================
# 8. 分频段能量汇总
# ==========================================

band_summary = band_df.groupby(
    [
        "Alpha",
        "SignalType",
        "Band"
    ],
    as_index=False
).agg(
    MeanEnergyRatio=(
        "EnergyRatio", "mean"
    ),
    StdEnergyRatio=(
        "EnergyRatio", "std"
    )
)

band_summary.to_csv(
    OUTPUT_DIR / "band_energy_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 9. 滤波恢复结果汇总
# ==========================================

filter_summary = valid.groupby(
    [
        "Alpha",
        "Cutoff",
        "Mode"
    ],
    as_index=False
).agg(
    MeanBER=("BER", "mean"),

    StdBER=("BER", "std"),

    MeanNC=("NC", "mean"),

    MeanHostRetention=(
        "HostRetention", "mean"
    ),

    MeanWatermarkRetention=(
        "WatermarkRetention", "mean"
    ),

    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),

    CompletedCases=("Audio", "count")
)

filter_summary.to_csv(
    OUTPUT_DIR / "filter_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

energy_summary = energy_df.groupby(
    ["Alpha", "Cutoff"],
    as_index=False
).agg(
    MeanHostRetention=(
        "HostRetention", "mean"
    ),

    MeanWatermarkRetention=(
        "WatermarkRetention", "mean"
    ),

    MaxLinearError=(
        "LinearDecompositionError", "max"
    )
)

energy_summary.to_csv(
    OUTPUT_DIR / "filter_energy_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 10. 原始音频与水印扰动能量对比
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5)
)

positions = np.arange(
    len(BAND_LABELS)
)

for ax, alpha in zip(axes, ALPHAS):

    part = band_summary[
        band_summary["Alpha"] == alpha
    ]

    for j, signal_type in enumerate([
        "Original",
        "Perturbation"
    ]):

        values = part[
            part["SignalType"] == signal_type
        ].set_index(
            "Band"
        ).reindex(BAND_LABELS)

        ax.bar(
            positions + (j - 0.5) * 0.36,
            values["MeanEnergyRatio"] * 100,
            width=0.36,
            label=signal_type
        )

    ax.set_xticks(
        positions,
        BAND_LABELS,
        rotation=25
    )

    ax.set_ylabel("Energy Ratio (%)")

    ax.set_title(
        f"Alpha={alpha}"
    )

    ax.set_ylim(0, 105)

    ax.grid(
        axis="y",
        alpha=0.3
    )

    ax.legend()

fig.suptitle(
    "Frequency Band Energy Distribution"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "band_energy_comparison.png",
    dpi=300
)


# ==========================================
# 11. 滤波后能量保留率
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

for ax, alpha in zip(axes, ALPHAS):

    part = energy_summary[
        energy_summary["Alpha"] == alpha
    ].sort_values("Cutoff")

    ax.plot(
        part["Cutoff"] / 1000,
        part["MeanHostRetention"] * 100,
        marker="o",
        label="Original Audio"
    )

    ax.plot(
        part["Cutoff"] / 1000,
        part["MeanWatermarkRetention"] * 100,
        marker="s",
        label="Watermark Perturbation"
    )

    ax.set_title(
        f"Alpha={alpha}"
    )

    ax.set_xlabel(
        "Lowpass Cutoff (kHz)"
    )

    ax.set_ylabel(
        "Energy Retention (%)"
    )

    ax.set_xticks(
        [4, 8, 12, 16]
    )

    ax.set_ylim(0, 105)

    ax.grid(alpha=0.3)
    ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "filter_energy_retention.png",
    dpi=300
)


# ==========================================
# 12. 三种滤波机制BER对照
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

modes = [
    "Full Filter",
    "Watermark Only",
    "Host Only"
]

for ax, alpha in zip(axes, ALPHAS):

    for mode in modes:

        part = filter_summary[
            (filter_summary["Alpha"] == alpha)
            & (filter_summary["Mode"] == mode)
        ].sort_values("Cutoff")

        ax.plot(
            part["Cutoff"] / 1000,
            part["MeanBER"],
            marker="o",
            label=mode
        )

    ax.set_xlabel(
        "Lowpass Cutoff (kHz)"
    )

    ax.set_ylabel("Mean BER")

    ax.set_title(
        f"Alpha={alpha}"
    )

    ax.set_xticks(
        [4, 8, 12, 16]
    )

    ax.set_ylim(0, 0.55)

    ax.grid(alpha=0.3)
    ax.legend()

fig.suptitle(
    "Controlled Lowpass Failure Analysis"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "failure_mechanism_ber.png",
    dpi=300
)


# ==========================================
# 13. 能量损失与BER关系
# ==========================================

full_filter = valid[
    valid["Mode"] == "Full Filter"
].copy()

fig, ax = plt.subplots(
    figsize=(8, 6)
)

for alpha in ALPHAS:

    part = full_filter[
        full_filter["Alpha"] == alpha
    ]

    ax.scatter(
        part["WatermarkRetention"] * 100,
        part["BER"],
        alpha=0.65,
        label=f"Alpha={alpha}"
    )

ax.set_xlabel(
    "Watermark Energy Retention (%)"
)

ax.set_ylabel("BER")

ax.set_title(
    "Watermark Energy Retention vs BER"
)

ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "energy_ber_relationship.png",
    dpi=300
)


# ==========================================
# 14. 高于8kHz的水印能量比例
# ==========================================

high_band = band_df[
    (band_df["SignalType"] == "Perturbation")
    & (
        band_df["Band"].isin(
            BAND_LABELS[2:]
        )
    )
]

high_summary = high_band.groupby(
    ["Audio", "Alpha"],
    as_index=False
)["EnergyRatio"].sum()

high_summary.to_csv(
    OUTPUT_DIR / "high_frequency_ratio.csv",
    index=False,
    encoding="utf-8-sig"
)


# ==========================================
# 15. 最终控制台汇总
# ==========================================

print("\n" + "=" * 70)

print("频域分布实验汇总")

print("=" * 70)

print(
    band_summary.to_string(index=False)
)

print("\n8kHz以上水印扰动能量比例：")

print(
    high_summary.groupby(
        "Alpha"
    )["EnergyRatio"].agg(
        ["mean", "std", "min", "max"]
    ).to_string()
)

print("\n滤波能量保留率汇总：")

print(
    energy_summary.to_string(
        index=False
    )
)

print("\n失效机理控制变量实验汇总：")

print(
    filter_summary.to_string(
        index=False
    )
)

baseline_records = valid[
    valid["Mode"] == "Baseline"
]

print("\n计划实验数量：", total_cases)
print("实际实验记录：", len(filter_df))
print("正常实验数量：", len(valid))
print("异常实验数量：", len(errors))

print(
    "无攻击精确恢复数量：",
    int(
        baseline_records[
            "ExactRecovery"
        ].sum()
    ),
    "/",
    len(baseline_records)
)

print(
    "控制组潜在削波总点数：",
    valid[
        "PotentialClippedSamples"
    ].sum()
)

print(
    "统计数量核对：",
    len(filter_df) == total_cases
)

print(
    "结果保存位置：",
    OUTPUT_DIR
)

print("\nR7频域失效机理实验全部结束！")

plt.show()
