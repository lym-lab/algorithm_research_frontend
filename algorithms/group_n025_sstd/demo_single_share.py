
from pathlib import Path

import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

from src.embedding import embed_single_share
from src.extraction import extract_single_share


root = Path(__file__).resolve().parent

output_dir = (
    root / "results" / "single_share"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

# =====================================
# 1. 读取测试音频
# =====================================

audio, sample_rate = sf.read(
    root / "data" / "audio"
    / "test_audio.wav"
)

# 使用前2.5秒音频进行单份额实验
audio = audio[:int(sample_rate * 2.5)]

# =====================================
# 2. 读取第一张秘密共享份额
# =====================================

shares = np.load(
    root / "results"
    / "secret_sharing" / "shares.npy"
)

original_share = shares[0]

alpha = 1.0

# =====================================
# 3. 将份额嵌入音频
# =====================================

watermarked_audio, metadata = (
    embed_single_share(
        audio,
        original_share,
        alpha=alpha
    )
)

# =====================================
# 4. 从音频中提取份额
# =====================================

recovered_float = extract_single_share(
    watermarked_audio,
    metadata,
    return_float=True
)

recovered_share = extract_single_share(
    watermarked_audio,
    metadata
)

# =====================================
# 5. 计算实验指标
# =====================================

max_error = np.max(
    np.abs(
        original_share.astype(np.float64)
        - recovered_float
    )
)

pixel_accuracy = np.mean(
    original_share == recovered_share
)

noise_power = np.sum(
    (audio - watermarked_audio) ** 2
)

signal_power = np.sum(audio ** 2)

snr_value = (
    float("inf")
    if noise_power == 0
    else 10 * np.log10(
        signal_power / noise_power
    )
)

success = np.array_equal(
    original_share,
    recovered_share
)

print("=" * 50)
print("SS-TD 单张秘密共享份额嵌入实验")
print("=" * 50)

print("音频采样率：", sample_rate)
print("音频采样点：", len(audio))
print("水印份额尺寸：", original_share.shape)
print("嵌入强度：", alpha)

print(
    "实际参与嵌入的采样点：",
    metadata["used_length"]
)

print(
    "嵌入奇异值数量：",
    metadata["rows"]
)

print("音频SNR：", snr_value, "dB")
print("份额最大浮点误差：", max_error)

print(
    "份额像素恢复准确率：",
    pixel_accuracy * 100, "%"
)

print("秘密份额完全恢复：", success)

# =====================================
# 6. 保存音频
# =====================================

sf.write(
    output_dir / "original_audio.wav",
    audio,
    sample_rate,
    subtype="FLOAT"
)

sf.write(
    output_dir / "watermarked_audio.wav",
    watermarked_audio,
    sample_rate,
    subtype="FLOAT"
)

# =====================================
# 7. 绘制份额恢复对比图
# =====================================

fig, axes = plt.subplots(
    1, 3, figsize=(12, 4)
)

error_image = np.abs(
    original_share.astype(np.int32)
    - recovered_share.astype(np.int32)
)

images = [
    original_share,
    recovered_share,
    error_image
]

titles = [
    "Original Share",
    "Extracted Share",
    "Extraction Error"
]

for ax, image, title in zip(
    axes, images, titles
):
    ax.imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=256
    )

    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()

fig.savefig(
    output_dir / "single_share_comparison.png",
    dpi=300
)

# =====================================
# 8. 绘制音频波形
# =====================================

points = int(sample_rate * 0.02)

time = np.arange(points) / sample_rate

fig, axes = plt.subplots(
    3, 1, figsize=(12, 8)
)

axes[0].plot(
    time, audio[:points]
)
axes[0].set_title("Original Audio")

axes[1].plot(
    time,
    watermarked_audio[:points]
)
axes[1].set_title("Watermarked Audio")

axes[2].plot(
    time,
    watermarked_audio[:points]
    - audio[:points]
)
axes[2].set_title("Watermark Difference")
axes[2].set_xlabel("Time (s)")

plt.tight_layout()

fig.savefig(
    output_dir / "audio_comparison.png",
    dpi=300
)

print("\n实验结果保存位置：", output_dir)

if success:
    print("单张份额嵌入提取实验通过！")
else:
    print("单张份额未完全恢复，需要排查误差")

plt.show()

assert success, "单张份额闭环测试失败"
