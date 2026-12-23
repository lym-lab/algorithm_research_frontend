
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt


# =====================================
# 1. 项目路径
# =====================================

ROOT = Path(__file__).resolve().parent

input_dir = ROOT / "data" / "audio" / "sqam_raw"
output_dir = ROOT / "data" / "audio" / "sqam_processed"

full_dir = output_dir / "full"
raw10_dir = output_dir / "10s_raw"
normalized_dir = output_dir / "10s_normalized"

result_dir = ROOT / "results" / "sqam_dataset"

for folder in [
    full_dir,
    raw10_dir,
    normalized_dir,
    result_dir
]:
    folder.mkdir(parents=True, exist_ok=True)


# =====================================
# 2. 固定音轨及类别
# =====================================

categories = {
    12: "Instrument",
    19: "Instrument",
    34: "Instrument",
    42: "Instrument",

    44: "Vocal",
    47: "Vocal",
    48: "Vocal",

    49: "Speech",
    50: "Speech",
    51: "Speech",
    52: "Speech",
    53: "Speech",
    54: "Speech",

    55: "Solo",
    58: "Solo",
    59: "Solo",

    64: "Choir_Orchestra",
    66: "Choir_Orchestra",

    69: "Pop",
    70: "Pop"
}

target_sr = 44100
target_duration = 10
target_samples = target_sr * target_duration

target_peak = 0.8

records = []


def rms(audio):
    return float(
        np.sqrt(np.mean(audio ** 2))
    )


print("=" * 65)
print("SQAM 20段真实音频数据集预处理")
print("=" * 65)


# =====================================
# 3. 逐个处理音频
# =====================================

for track, category in sorted(categories.items()):

    filename = f"s{track:02d}.wav"
    source_path = input_dir / filename

    print("\n正在处理：", filename)

    if not source_path.exists():

        records.append({
            "Track": track,
            "Audio": filename,
            "Category": category,
            "Status": "Missing"
        })

        print("文件不存在，跳过")
        continue

    info = sf.info(source_path)

    audio, sr = sf.read(
        source_path,
        dtype="float64"
    )

    # 不自动改变格式，先进行检查

    if (
        sr != target_sr
        or audio.ndim != 1
        or info.subtype != "PCM_16"
        or len(audio) < target_samples
        or not np.all(np.isfinite(audio))
    ):
        records.append({
            "Track": track,
            "Audio": filename,
            "Category": category,
            "Status": "InvalidFormat"
        })

        print("音频格式不符合要求")
        continue

    original_peak = float(
        np.max(np.abs(audio))
    )

    original_rms = rms(audio)

    # ---------------------------------
    # 3.1 保留完整音频
    # ---------------------------------

    shutil.copy2(
        source_path,
        full_dir / filename
    )

    # ---------------------------------
    # 3.2 截取中间10秒
    # 不改变原始幅值
    # ---------------------------------

    start = (
        len(audio) - target_samples
    ) // 2

    end = start + target_samples

    raw10 = audio[start:end].copy()

    sf.write(
        raw10_dir / filename,
        raw10,
        sr,
        subtype="PCM_16"
    )

    # ---------------------------------
    # 3.3 生成归一化对照音频
    # ---------------------------------

    raw_peak = float(
        np.max(np.abs(raw10))
    )

    if raw_peak < 1e-8:

        records.append({
            "Track": track,
            "Audio": filename,
            "Category": category,
            "Status": "SilentSegment"
        })

        print("中间10秒接近静音")
        continue

    gain = target_peak / raw_peak

    normalized = raw10 * gain

    sf.write(
        normalized_dir / filename,
        normalized,
        sr,
        subtype="PCM_16"
    )

    # ---------------------------------
    # 3.4 记录数据集信息
    # ---------------------------------

    records.append({
        "Track": track,
        "Audio": filename,
        "Category": category,

        "Subset": (
            "Speech"
            if category == "Speech"
            else "Extended"
        ),

        "SampleRate": sr,
        "Channels": 1,
        "Subtype": info.subtype,

        "OriginalDuration": len(audio) / sr,
        "OriginalSamples": len(audio),
        "OriginalPeak": original_peak,
        "OriginalRMS": original_rms,

        "CropStartSample": start,
        "CropEndSample": end,
        "CropStartSeconds": start / sr,
        "ProcessedDuration": len(raw10) / sr,
        "ProcessedSamples": len(raw10),

        "Raw10sPeak": raw_peak,
        "Raw10sRMS": rms(raw10),

        "NormalizationGain": gain,
        "NormalizedPeak": float(
            np.max(np.abs(normalized))
        ),

        "Status": "Completed"
    })

    print("类别：", category)
    print("原始时长：", len(audio) / sr)
    print("原始峰值：", original_peak)
    print("截取起始时间：", start / sr)
    print("10秒音频峰值：", raw_peak)
    print("10秒音频RMS：", rms(raw10))
    print("归一化系数：", gain)
    print("处理完成！")


# =====================================
# 4. 保存数据集清单
# =====================================

df = pd.DataFrame(records)

df.to_csv(
    result_dir / "dataset_manifest.csv",
    index=False,
    encoding="utf-8-sig"
)

valid = df[
    df["Status"] == "Completed"
].copy()

if valid.empty:
    raise RuntimeError("没有可用音频")

summary = valid.groupby(
    "Category",
    as_index=False
).agg(
    AudioCount=("Audio", "count"),
    MeanDuration=("OriginalDuration", "mean"),
    MeanPeak=("OriginalPeak", "mean"),
    MeanRMS=("OriginalRMS", "mean")
)

summary.to_csv(
    result_dir / "dataset_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================
# 5. 绘制数据集统计图
# =====================================

fig, axes = plt.subplots(
    2, 2, figsize=(15, 10)
)

axes[0, 0].bar(
    valid["Audio"],
    valid["OriginalDuration"]
)

axes[0, 0].set_title(
    "Original Audio Duration"
)

axes[0, 0].set_ylabel("Seconds")

axes[0, 1].bar(
    valid["Audio"],
    valid["OriginalPeak"]
)

axes[0, 1].set_title(
    "Original Peak Amplitude"
)

axes[1, 0].bar(
    valid["Audio"],
    valid["Raw10sRMS"]
)

axes[1, 0].set_title(
    "10s Audio RMS"
)

axes[1, 1].bar(
    summary["Category"],
    summary["AudioCount"]
)

axes[1, 1].set_title(
    "Audio Category Distribution"
)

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
    result_dir / "dataset_statistics.png",
    dpi=300,
    bbox_inches="tight"
)


# =====================================
# 6. 输出最终结果
# =====================================

print("\n" + "=" * 65)
print("SQAM 数据集处理结果")
print("=" * 65)

print(
    valid[[
        "Audio",
        "Category",
        "OriginalDuration",
        "Raw10sPeak",
        "Raw10sRMS",
        "Status"
    ]].to_string(index=False)
)

print("\n类别统计：")
print(summary.to_string(index=False))

print("\n计划处理音频数量：", len(categories))
print("成功处理数量：", len(valid))
print("未成功处理数量：", len(categories) - len(valid))

print(
    "语音子集数量：",
    int((valid["Category"] == "Speech").sum())
)

print("原始完整音频目录：", full_dir)
print("10秒原幅值音频目录：", raw10_dir)
print("10秒归一化音频目录：", normalized_dir)
print("统计结果目录：", result_dir)

assert len(valid) == 20, "部分音频未通过检查"

print("\nSQAM 数据集预处理全部完成！")

plt.show()
