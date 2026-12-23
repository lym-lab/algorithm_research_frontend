
from pathlib import Path
from io import BytesIO
from time import perf_counter
from math import gcd
import sys
import tempfile
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt
import imageio_ffmpeg

from PIL import Image
from scipy.signal import butter, sosfiltfilt
from scipy.signal import resample_poly

from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.metadata import save_metadata, load_metadata
from src.metrics import evaluate


# =====================================
# 1. 路径配置
# =====================================

input_dir = (
    ROOT / "data" / "audio"
    / "sqam_processed" / "10s_raw"
)

watermark_path = (
    ROOT / "data" / "watermarks"
    / "cameraman_64.png"
)

output_dir = (
    ROOT / "results"
    / "sqam_full_robustness"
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

watermark = np.array(
    Image.open(watermark_path).convert("L"),
    dtype=np.uint8
)

assert watermark.shape == (64, 64)


# =====================================
# 2. 实验参数
# =====================================

SR = 44100
ALPHAS = [0.25, 1.0]

K, N = 2, 4

KEY1 = 173
KEY2 = 91
SEED = 42

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

print("FFmpeg路径：", FFMPEG)

print(
    "FFmpeg版本：",
    imageio_ffmpeg.get_ffmpeg_version()
)


# =====================================
# 3. 基础辅助函数
# =====================================

def rms(x):

    x = np.asarray(x, dtype=np.float64)

    return float(
        np.sqrt(np.mean(x ** 2))
    )


def snr(reference, test):

    reference = np.asarray(
        reference, dtype=np.float64
    )

    test = np.asarray(
        test, dtype=np.float64
    )

    signal_power = np.sum(
        reference ** 2
    )

    error_power = np.sum(
        (reference - test) ** 2
    )

    if error_power == 0:
        return float("inf")

    if signal_power == 0:
        return float("-inf")

    return float(
        10 * np.log10(
            signal_power / error_power
        )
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


def fix_length(audio, target):

    audio = np.asarray(
        audio,
        dtype=np.float64
    )

    if len(audio) > target:

        return audio[:target].copy()

    if len(audio) < target:

        return np.pad(
            audio,
            (0, target - len(audio))
        )

    return audio.copy()


# =====================================
# 4. 各类音频攻击函数
# =====================================

# 4.1 高斯白噪声

def gaussian_noise(audio, target_snr, seed):

    rng = np.random.default_rng(seed)

    noise = rng.standard_normal(
        len(audio)
    )

    noise_rms = rms(noise)

    signal_rms = rms(audio)

    required_noise_rms = (
        signal_rms
        / (10 ** (target_snr / 20))
    )

    noise = noise * (
        required_noise_rms
        / max(noise_rms, 1e-15)
    )

    return audio + noise


# 4.2 低通滤波

def lowpass(audio, cutoff):

    sos = butter(
        6,
        cutoff,
        btype="lowpass",
        fs=SR,
        output="sos"
    )

    return sosfiltfilt(
        sos, audio
    )


# 4.3 重采样

def resampling(audio, target_sr):

    divisor = gcd(SR, target_sr)

    downsampled = resample_poly(
        audio,
        target_sr // divisor,
        SR // divisor
    )

    restored = resample_poly(
        downsampled,
        SR // divisor,
        target_sr // divisor
    )

    return restored


# 4.4 幅度缩放

def gain_attack(audio, gain):

    return audio * gain


# 4.5 回声攻击

def echo_attack(audio, delay_ms, decay=0.3):

    delay = int(
        SR * delay_ms / 1000
    )

    result = audio.copy()

    if 0 < delay < len(audio):

        result[delay:] += (
            decay * audio[:-delay]
        )

    return result


# 4.6 模拟低位深量化

def quantization_attack(audio, bits):

    scale = 2 ** (bits - 1)

    limited = np.clip(
        audio,
        -1.0,
        1.0 - 1.0 / scale
    )

    return (
        np.round(limited * scale)
        / scale
    )


# 4.7 MP3和AAC压缩

def codec_attack(audio, codec, bitrate, folder):

    folder = Path(folder)

    source = folder / "input.wav"
    decoded = folder / "decoded.wav"

    sf.write(
        source,
        audio,
        SR,
        subtype="PCM_16"
    )

    if codec == "MP3":

        compressed = folder / "audio.mp3"

        encoder = "libmp3lame"

    elif codec == "AAC":

        compressed = folder / "audio.m4a"

        encoder = "aac"

    else:

        raise ValueError(
            f"不支持的编码：{codec}"
        )

    encode_command = [
        FFMPEG,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(source),
        "-vn",
        "-ac", "1",
        "-ar", str(SR),
        "-c:a", encoder,
        "-b:a", f"{bitrate}k",
        str(compressed)
    ]

    subprocess.run(
        encode_command,
        check=True,
        capture_output=True
    )

    decode_command = [
        FFMPEG,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(compressed),
        "-ac", "1",
        "-ar", str(SR),
        "-c:a", "pcm_s16le",
        str(decoded)
    ]

    subprocess.run(
        decode_command,
        check=True,
        capture_output=True
    )

    restored, sr = sf.read(
        decoded,
        dtype="float64"
    )

    assert sr == SR

    return restored


# =====================================
# 5. 定义28种实验条件
# =====================================

attacks = [
    ("None", "None", 0)
]

for value in [20, 30, 40, 50]:

    attacks.append((
        "Noise",
        f"Noise_{value}dB",
        value
    ))

for value in [64, 128, 192, 320]:

    attacks.append((
        "MP3",
        f"MP3_{value}kbps",
        value
    ))

for value in [64, 128, 192, 256]:

    attacks.append((
        "AAC",
        f"AAC_{value}kbps",
        value
    ))

for value in [4000, 8000, 12000, 16000]:

    attacks.append((
        "Lowpass",
        f"Lowpass_{value}Hz",
        value
    ))

for value in [8000, 16000, 22050]:

    attacks.append((
        "Resampling",
        f"Resampling_{value}Hz",
        value
    ))

for value in [0.5, 0.8, 1.2, 1.5]:

    attacks.append((
        "Gain",
        f"Gain_{value}",
        value
    ))

for value in [50, 100]:

    attacks.append((
        "Echo",
        f"Echo_{value}ms",
        value
    ))

for value in [8, 12]:

    attacks.append((
        "Quantization",
        f"Quantization_{value}bit",
        value
    ))

assert len(attacks) == 28


# =====================================
# 6. 统一攻击接口
# =====================================

def apply_attack(
        audio, family, value,
        seed, temp_folder):

    if family == "None":

        return audio.copy()

    if family == "Noise":

        return gaussian_noise(
            audio, value, seed
        )

    if family == "Lowpass":

        return lowpass(
            audio, value
        )

    if family == "Resampling":

        return resampling(
            audio, value
        )

    if family == "Gain":

        return gain_attack(
            audio, value
        )

    if family == "Echo":

        return echo_attack(
            audio, value
        )

    if family == "Quantization":

        return quantization_attack(
            audio, value
        )

    if family in ["MP3", "AAC"]:

        return codec_attack(
            audio,
            family,
            value,
            temp_folder
        )

    raise ValueError(
        f"未知攻击类型：{family}"
    )


# =====================================
# 7. 初始化实验
# =====================================

records = []
examples = {}

total_cases = (
    len(manifest)
    * len(ALPHAS)
    * len(attacks)
)

case_index = 0

result_path = (
    output_dir / "robustness_results.csv"
)

selected_audio = [
    "s49.wav",
    "s59.wav",
    "s64.wav"
]

selected_attacks = [
    "None",
    "Noise_30dB",
    "MP3_128kbps",
    "AAC_128kbps",
    "Lowpass_8000Hz",
    "Resampling_16000Hz",
    "Gain_0.8"
]

print("\n" + "=" * 65)
print("SQAM完整真实音频鲁棒性实验")
print("=" * 65)

print("音频数量：", len(manifest))
print("Alpha列表：", ALPHAS)
print("攻击条件数量：", len(attacks))
print("计划实验数量：", total_cases)


# =====================================
# 8. 开始实验
# =====================================

with tempfile.TemporaryDirectory() as folder:

    folder = Path(folder)

    meta_path = (
        folder / "metadata.npz"
    )

    for audio_index, item in enumerate(
            manifest.itertuples(index=False)):

        audio, sr = sf.read(
            input_dir / item.Audio,
            dtype="float64"
        )

        assert sr == SR
        assert audio.ndim == 1
        assert len(audio) == 441000

        for alpha in ALPHAS:

            # 同一个音频和Alpha只嵌入一次

            marked, metadata = embed_watermark(
                audio,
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

            loaded_meta = load_metadata(
                meta_path
            )

            baseline = pcm16_roundtrip(
                marked
            )

            baseline_snr = snr(
                audio, baseline
            )

            baseline_recovered = (
                extract_watermark(
                    baseline,
                    loaded_meta,
                    selected_indices=[1, 2]
                )
            )

            baseline_exact = bool(
                np.array_equal(
                    watermark,
                    baseline_recovered
                )
            )

            print("\n" + "=" * 60)

            print(
                item.Audio,
                "Alpha =", alpha
            )

            print(
                "基准音频SNR：",
                baseline_snr
            )

            print(
                "无攻击恢复：",
                baseline_exact
            )

            # -------------------------
            # 对同一个带水印音频施加攻击
            # -------------------------

            for family, name, value in attacks:

                case_index += 1

                base_record = {
                    "Audio": item.Audio,
                    "Category": item.Category,
                    "Subset": item.Subset,
                    "Alpha": alpha,
                    "AttackFamily": family,
                    "Attack": name,
                    "AttackParameter": value,
                    "BaselineSNR": baseline_snr,
                    "BaselineExactRecovery":
                        baseline_exact
                }

                print("\n" + "-" * 55)

                print(
                    f"[{case_index}/{total_cases}]",
                    item.Audio,
                    alpha,
                    name
                )

                try:

                    start = perf_counter()

                    attacked_raw = apply_attack(
                        baseline.copy(),
                        family,
                        value,
                        seed=SEED + audio_index,
                        temp_folder=folder
                    )

                    attack_time = (
                        perf_counter() - start
                    )

                    original_length = (
                        len(attacked_raw)
                    )

                    length_difference = (
                        original_length
                        - len(baseline)
                    )

                    attacked_raw = fix_length(
                        attacked_raw,
                        len(baseline)
                    )

                    assert np.all(
                        np.isfinite(attacked_raw)
                    )

                    clipped_samples = int(
                        np.count_nonzero(
                            (attacked_raw < -1)
                            | (
                                attacked_raw
                                > 32767 / 32768
                            )
                        )
                    )

                    # 统一模拟实际PCM16存储

                    if family == "None":

                        attacked = baseline.copy()

                    elif family in ["MP3", "AAC"]:

                        attacked = attacked_raw

                    else:

                        attacked = pcm16_roundtrip(
                            attacked_raw
                        )

                    start = perf_counter()

                    recovered, details = (
                        extract_watermark(
                            attacked,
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
                        attacked,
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

                    attack_snr = snr(
                        baseline,
                        attacked
                    )

                    record = {
                        **base_record,
                        **metrics,

                        "AttackSNR":
                            attack_snr,

                        "ExactRecovery":
                            exact,

                        "InvalidPixels":
                            details[
                                "invalid_pixel_count"
                            ],

                        "PotentialClippedSamples":
                            clipped_samples,

                        "LengthDifference":
                            length_difference,

                        "AttackTime":
                            attack_time,

                        "ExtractionTime":
                            extraction_time,

                        "Status":
                            "Completed"
                    }

                    if (
                        item.Audio in selected_audio
                        and name in selected_attacks
                    ):

                        examples[
                            (
                                item.Audio,
                                alpha,
                                name
                            )
                        ] = recovered.copy()

                        sample_folder = (
                            example_dir
                            / Path(item.Audio).stem
                            / f"alpha_{alpha}"
                        )

                        sample_folder.mkdir(
                            parents=True,
                            exist_ok=True
                        )

                        Image.fromarray(
                            recovered.astype(
                                np.uint8
                            )
                        ).save(
                            sample_folder
                            / f"{name}.png"
                        )

                    records.append(record)

                    print(
                        "攻击SNR：",
                        round(attack_snr, 4)
                    )

                    print("BER：", metrics["BER"])
                    print("NC：", metrics["NC"])

                    print(
                        "精确恢复：",
                        exact
                    )

                    print(
                        "长度变化：",
                        length_difference
                    )

                    print(
                        "潜在削波点：",
                        clipped_samples
                    )

                except Exception as error:

                    message = str(error)

                    if isinstance(
                            error,
                            subprocess.CalledProcessError):

                        if error.stderr:

                            message += " | " + (
                                error.stderr.decode(
                                    "utf-8",
                                    errors="replace"
                                )
                            )

                    records.append({
                        **base_record,

                        "Status": "Error",

                        "ErrorMessage": message
                    })

                    print(
                        "实验异常：",
                        message
                    )

                # 保存阶段性实验结果

                if case_index % 10 == 0:

                    pd.DataFrame(records).to_csv(
                        result_path,
                        index=False,
                        encoding="utf-8-sig"
                    )


# =====================================
# 9. 保存实验记录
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

errors = df[
    df["Status"] == "Error"
].copy()

errors.to_csv(
    output_dir / "errors.csv",
    index=False,
    encoding="utf-8-sig"
)

if valid.empty:

    raise RuntimeError(
        "没有正常完成的实验"
    )


# =====================================
# 10. 攻击类型详细汇总
# =====================================

summary = valid.groupby(
    ["Alpha", "AttackFamily", "Attack"],
    as_index=False
).agg(
    MeanBER=("BER", "mean"),
    StdBER=("BER", "std"),

    MeanNC=("NC", "mean"),

    MeanAttackSNR=("AttackSNR", "mean"),

    MeanBaselineSNR=(
        "BaselineSNR", "mean"
    ),

    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),

    ExactRecoveryCount=(
        "ExactRecovery", "sum"
    ),

    MeanInvalidPixels=(
        "InvalidPixels", "mean"
    ),

    CompletedCases=("Audio", "count")
)

summary.to_csv(
    output_dir / "attack_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 11. 按攻击大类汇总
# =====================================

attack_only = valid[
    valid["AttackFamily"] != "None"
].copy()

family_summary = attack_only.groupby(
    ["Alpha", "AttackFamily"],
    as_index=False
).agg(
    MeanBER=("BER", "mean"),

    MeanNC=("NC", "mean"),

    ExactRecoveryRate=(
        "ExactRecovery", "mean"
    ),

    CompletedCases=("Audio", "count")
)

family_summary.to_csv(
    output_dir / "attack_family_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 12. 语音和扩展数据集对照
# =====================================

subset_summary = valid.groupby(
    ["Subset", "Alpha", "Attack"],
    as_index=False
).agg(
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
# 13. BER及NC综合热力图
# =====================================

attack_names = [
    item[1] for item in attacks
]

for metric, title, cmap in [
    ("MeanBER", "Mean BER", "RdYlGn_r"),
    ("MeanNC", "Mean NC", "RdYlGn"),
    (
        "ExactRecoveryRate",
        "Exact Recovery Rate",
        "RdYlGn"
    )
]:

    table = summary.pivot_table(
        index="Attack",
        columns="Alpha",
        values=metric
    )

    table = table.reindex(
        index=attack_names,
        columns=ALPHAS
    )

    fig, ax = plt.subplots(
        figsize=(7, 15)
    )

    im = ax.imshow(
        table.values,
        aspect="auto",
        cmap=cmap,
        vmin=0,
        vmax=1
    )

    ax.set_xticks(
        range(len(ALPHAS)),
        [str(a) for a in ALPHAS]
    )

    ax.set_yticks(
        range(len(attack_names)),
        attack_names
    )

    ax.set_xlabel("Alpha")

    ax.set_title(title)

    for i in range(len(attack_names)):

        for j in range(len(ALPHAS)):

            value = table.iloc[i, j]

            if np.isfinite(value):

                ax.text(
                    j, i,
                    f"{value:.4f}",
                    ha="center",
                    va="center",
                    fontsize=9
                )

    fig.colorbar(
        im, ax=ax
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{metric}_heatmap.png",
        dpi=300,
        bbox_inches="tight"
    )


# =====================================
# 14. 各类攻击总体BER
# =====================================

families = [
    "Noise",
    "MP3",
    "AAC",
    "Lowpass",
    "Resampling",
    "Gain",
    "Echo",
    "Quantization"
]

positions = np.arange(
    len(families)
)

fig, ax = plt.subplots(
    figsize=(13, 6)
)

for j, alpha in enumerate(ALPHAS):

    part = family_summary[
        family_summary["Alpha"] == alpha
    ].set_index(
        "AttackFamily"
    ).reindex(families)

    ax.bar(
        positions + (j - 0.5) * 0.36,

        part["MeanBER"],

        width=0.36,

        label=f"Alpha={alpha}"
    )

ax.set_xticks(
    positions,
    families,
    rotation=30
)

ax.set_ylabel("Mean BER")

ax.set_title(
    "Robustness under Different Attack Families"
)

ax.grid(
    axis="y",
    alpha=0.3
)

ax.legend()

fig.tight_layout()

fig.savefig(
    output_dir / "attack_family_ber.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 15. 典型水印恢复结果
# =====================================

for filename in selected_audio:

    fig, axes = plt.subplots(
        3,
        len(selected_attacks),
        figsize=(17, 8)
    )

    for j, name in enumerate(
            selected_attacks):

        axes[0, j].imshow(
            watermark,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[0, j].set_title(
            name,
            fontsize=9
        )

        axes[0, j].axis("off")

        for i, alpha in enumerate(
                ALPHAS, start=1):

            image = examples.get((
                filename,
                alpha,
                name
            ))

            if image is not None:

                axes[i, j].imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=255
                )

            axes[i, j].set_title(
                f"Alpha={alpha}"
            )

            axes[i, j].axis("off")

    fig.suptitle(
        f"Recovery under Attacks: {filename}"
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        / f"{Path(filename).stem}_comparison.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)


# =====================================
# 16. 输出最终统计
# =====================================

print("\n" + "=" * 70)
print("SQAM完整鲁棒性实验结果")
print("=" * 70)

print(
    summary.to_string(index=False)
)

print("\n各类攻击汇总：")

print(
    family_summary.to_string(
        index=False
    )
)

print("\n语音及扩展子集汇总：")

print(
    subset_summary.to_string(
        index=False
    )
)

baseline_records = valid[
    valid["AttackFamily"] == "None"
]

print("\n计划实验数量：", total_cases)

print("实际记录数量：", len(df))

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
    "攻击后精确恢复数量：",
    int(
        attack_only[
            "ExactRecovery"
        ].sum()
    ),
    "/",
    len(attack_only)
)

print(
    "统计数量核对：",
    len(df) == total_cases
)

print(
    "实验结果保存位置：",
    output_dir
)

print("\n完整鲁棒性实验全部结束！")

plt.show()
