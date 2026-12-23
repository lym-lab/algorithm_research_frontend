
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json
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
from src.metadata import save_metadata
from src.metrics import evaluate


# =====================================
# 1. 实验参数
# =====================================

output_dir = (
    ROOT / "results" / "clipping_experiment"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

alpha = 3.0
k = 2
n = 4

key1 = 173
key2 = 91
seed = 42

audio, sr = sf.read(
    ROOT / "data" / "audio" / "test_audio.wav"
)

watermark = np.array(
    Image.open(
        ROOT / "data" / "watermarks"
        / "cameraman_64.png"
    ).convert("L")
)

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
# 2. 只执行一次水印嵌入
# =====================================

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

save_metadata(
    output_dir / "watermark_key.npz",
    metadata
)

upper = 32767 / 32768
lower = -1.0

peak = float(
    np.max(np.abs(marked))
)

clipped_count = int(
    np.count_nonzero(
        (marked < lower)
        | (marked > upper)
    )
)

print("=" * 60)
print("PCM16削波失效原因控制变量实验")
print("=" * 60)

print("Alpha：", alpha)
print("带水印音频峰值：", peak)
print("潜在削波采样点数：", clipped_count)


# =====================================
# 3. A组：内存浮点音频
# =====================================

memory_audio = marked.copy()


# =====================================
# 4. B组：FLOAT WAV
# =====================================

float_path = output_dir / "float.wav"

sf.write(
    float_path,
    marked,
    sr,
    subtype="FLOAT"
)

float_audio, _ = sf.read(float_path)


# =====================================
# 5. C组：只进行模拟削波
# 不进行16-bit量化
# =====================================

clip_only_audio = np.clip(
    marked,
    lower,
    upper
)

sf.write(
    output_dir / "clip_only.wav",
    clip_only_audio,
    sr,
    subtype="FLOAT"
)


# =====================================
# 6. D组：普通PCM16
# =====================================

pcm_path = output_dir / "normal_pcm16.wav"

sf.write(
    pcm_path,
    marked,
    sr,
    subtype="PCM_16"
)

normal_pcm_audio, _ = sf.read(
    pcm_path
)


# =====================================
# 7. E组：防削波幅度缩放
# =====================================

# 缩放后音频峰值不超过0.99
gain = min(
    1.0,
    0.99 / max(peak, 1e-12)
)

scaled_audio = marked * gain

safe_pcm_path = (
    output_dir / "safe_pcm16.wav"
)

sf.write(
    safe_pcm_path,
    scaled_audio,
    sr,
    subtype="PCM_16"
)

safe_pcm_audio, _ = sf.read(
    safe_pcm_path
)

# 提取前恢复嵌入时的幅度
safe_extraction_audio = (
    safe_pcm_audio / gain
)

with open(
        output_dir / "gain.json",
        "w",
        encoding="utf-8") as file:

    json.dump(
        {"gain": float(gain)},
        file,
        indent=2
    )

print("防削波缩放系数：", gain)


# =====================================
# 8. 分别验证五组实验
# =====================================

# 第2项：实际存储或处理后的音频
# 第3项：用于水印提取的音频

cases = [
    (
        "Memory",
        memory_audio,
        memory_audio
    ),
    (
        "FLOAT WAV",
        float_audio,
        float_audio
    ),
    (
        "Clip Only",
        clip_only_audio,
        clip_only_audio
    ),
    (
        "Normal PCM16",
        normal_pcm_audio,
        normal_pcm_audio
    ),
    (
        "Safe PCM16",
        safe_pcm_audio,
        safe_extraction_audio
    )
]

records = []
recovered_images = []

for name, stored_audio, extraction_audio in cases:

    recovered, details = extract_watermark(
        extraction_audio,
        metadata,
        return_details=True
    )

    metrics = evaluate(
        audio,
        stored_audio,
        watermark,
        recovered,
        sr
    )

    share_errors = []
    share_accuracies = []

    for i, segment in enumerate(
            metadata["segments"]):

        start = segment["start"]
        end = segment["end"]

        recovered_share = extract_single_share(
            extraction_audio[start:end],
            segment,
            return_float=True
        )

        error = np.abs(
            recovered_share
            - original_shares[i]
        )

        share_errors.append(
            float(np.max(error))
        )

        recovered_integer = np.clip(
            np.rint(recovered_share),
            0,
            256
        ).astype(np.uint16)

        share_accuracies.append(
            float(np.mean(
                recovered_integer
                == original_shares[i]
            ))
        )

    wrong_bits = int(
        np.count_nonzero(
            np.unpackbits(
                watermark.ravel()
            )
            != np.unpackbits(
                recovered.ravel()
            )
        )
    )

    exact = bool(
        np.array_equal(
            watermark,
            recovered
        )
    )

    extraction_signal_error = float(
        np.sqrt(
            np.mean(
                (extraction_audio - marked) ** 2
            )
        )
    )

    records.append({
        "Mode": name,
        **metrics,
        "WrongBits": wrong_bits,
        "MaxShareError": max(share_errors),
        "MeanShareAccuracy": np.mean(
            share_accuracies
        ),
        "ExtractionSignalRMSE":
            extraction_signal_error,
        "StoredPeak": float(
            np.max(np.abs(stored_audio))
        ),
        "InvalidPixels": details[
            "invalid_pixel_count"
        ],
        "ExactRecovery": exact,
        "Gain": gain if name == "Safe PCM16" else 1.0
    })

    recovered_images.append(
        recovered.copy()
    )

    filename = (
        name.lower()
        .replace(" ", "_")
    )

    Image.fromarray(recovered).save(
        output_dir / f"recovered_{filename}.png"
    )

    print("\n实验组：", name)
    print("BER：", metrics["BER"])
    print("NC：", metrics["NC"])
    print("错误比特数：", wrong_bits)
    print("最大份额误差：", max(share_errors))
    print("精确恢复：", exact)


# =====================================
# 9. 保存实验数据
# =====================================

df = pd.DataFrame(records)

df.to_csv(
    output_dir / "clipping_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("实验汇总")
print("=" * 60)

print(
    df[[
        "Mode",
        "SNR",
        "BER",
        "NC",
        "WrongBits",
        "MaxShareError",
        "ExactRecovery"
    ]].to_string(index=False)
)


# =====================================
# 10. 绘制恢复图像与误差图
# =====================================

fig, axes = plt.subplots(
    2, 6,
    figsize=(18, 7)
)

images = [
    watermark,
    *recovered_images
]

titles = [
    "Original",
    *[case[0] for case in cases]
]

for i, (image, title) in enumerate(
        zip(images, titles)):

    axes[0, i].imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[0, i].set_title(title)
    axes[0, i].axis("off")

    error = np.abs(
        watermark.astype(np.int32)
        - image.astype(np.int32)
    )

    axes[1, i].imshow(
        error,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[1, i].set_title(
        "Recovery Error"
    )

    axes[1, i].axis("off")

fig.tight_layout()

fig.savefig(
    output_dir / "clipping_comparison.png",
    dpi=300
)


# =====================================
# 11. 绘制BER与份额误差
# =====================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

positions = np.arange(len(df))

axes[0].bar(
    positions,
    df["BER"]
)

axes[0].set_xticks(
    positions,
    df["Mode"],
    rotation=20
)

axes[0].set_title("BER Comparison")
axes[0].set_ylabel("BER")

axes[1].bar(
    positions,
    np.maximum(
        df["MaxShareError"],
        1e-16
    )
)

axes[1].axhline(
    0.5,
    linestyle="--",
    label="0.5 Reference"
)

axes[1].set_yscale("log")

axes[1].set_xticks(
    positions,
    df["Mode"],
    rotation=20
)

axes[1].set_title(
    "Maximum Share Recovery Error"
)

axes[1].legend()

fig.tight_layout()

fig.savefig(
    output_dir / "clipping_metrics.png",
    dpi=300
)


# =====================================
# 12. 绘制首次超幅位置附近的波形
# =====================================

overflow = np.flatnonzero(
    (marked < lower)
    | (marked > upper)
)

if len(overflow) > 0:

    center = overflow[0]

    left = max(
        0,
        center - 30
    )

    right = min(
        len(marked),
        center + 31
    )

    time = np.arange(
        left, right
    ) / sr

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    ax.plot(
        time,
        marked[left:right],
        label="Original Watermarked",
        marker="."
    )

    ax.plot(
        time,
        normal_pcm_audio[left:right],
        label="Normal PCM16",
        linestyle="--"
    )

    ax.plot(
        time,
        safe_extraction_audio[left:right],
        label="Safe PCM16 Gain Restored",
        linestyle=":"
    )

    ax.axhline(
        upper,
        linestyle="--",
        label="PCM16 Upper Limit"
    )

    ax.axhline(
        lower,
        linestyle="--",
        label="PCM16 Lower Limit"
    )

    ax.set_title(
        "Waveform Near First Overflow Sample"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "clipping_waveform.png",
        dpi=300
    )

print("\n削波控制变量实验结束！")
print("结果保存位置：", output_dir)

plt.show()
