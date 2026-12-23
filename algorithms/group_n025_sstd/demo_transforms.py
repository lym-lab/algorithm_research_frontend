
from pathlib import Path
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

from src.transforms import (
    decompose_watermark,
    reconstruct_watermark,
    decompose_audio,
    reconstruct_audio
)

root = Path(__file__).resolve().parent

output_dir = root / "results" / "transforms"

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

# ====================================
# 1. 测试水印份额变换
# ====================================

shares = np.load(
    root / "results"
    / "secret_sharing" / "shares.npy"
)

share = shares[0]

watermark_meta = decompose_watermark(share)

recovered_share = reconstruct_watermark(
    watermark_meta
)

share_error = np.max(
    np.abs(
        share.astype(np.float64)
        - recovered_share
    )
)

# 转回有限域中的整数
recovered_share_integer = np.clip(
    np.rint(recovered_share),
    0, 256
).astype(np.uint16)

share_success = np.array_equal(
    share,
    recovered_share_integer
)

print("=" * 50)
print("水印份额变换测试")
print("=" * 50)

print("份额尺寸：", share.shape)
print("奇异值数量：", len(watermark_meta["S"]))
print("最大重建误差：", share_error)
print("整数份额完全恢复：", share_success)

assert share_error < 1e-8
assert share_success


# ====================================
# 2. 测试音频变换
# ====================================

audio_path = (
    root / "data" / "audio"
    / "test_audio.wav"
)

audio, sample_rate = sf.read(audio_path)

audio_meta = decompose_audio(audio)

recovered_audio = reconstruct_audio(
    audio_meta
)

audio_error = np.max(
    np.abs(audio - recovered_audio)
)

audio_success = np.allclose(
    audio,
    recovered_audio,
    atol=1e-10
)

print("\n" + "=" * 50)
print("音频变换测试")
print("=" * 50)

print("采样率：", sample_rate)
print("音频长度：", len(audio))
print("奇异值数量：", len(audio_meta["S"]))
print("最大重建误差：", audio_error)
print("音频重建一致：", audio_success)

assert audio_success
assert audio_error < 1e-10

sf.write(
    output_dir / "reconstructed_audio.wav",
    recovered_audio,
    sample_rate,
    subtype="FLOAT"
)


# ====================================
# 3. 绘制水印份额对比图
# ====================================

fig, axes = plt.subplots(
    1, 3, figsize=(12, 4)
)

axes[0].imshow(
    share,
    cmap="gray", vmin=0, vmax=256
)
axes[0].set_title("Original Share")

axes[1].imshow(
    recovered_share_integer,
    cmap="gray", vmin=0, vmax=256
)
axes[1].set_title("Recovered Share")

axes[2].imshow(
    np.abs(
        share.astype(np.float64)
        - recovered_share_integer
    ),
    cmap="gray", vmin=0, vmax=256
)
axes[2].set_title("Recovery Error")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

fig.savefig(
    output_dir / "share_reconstruction.png",
    dpi=300
)

# ====================================
# 4. 绘制音频波形与误差
# ====================================

fig, axes = plt.subplots(
    3, 1, figsize=(12, 8)
)

# 展示前0.02秒波形
points = int(sample_rate * 0.02)
time = np.arange(points) / sample_rate

axes[0].plot(time, audio[:points])
axes[0].set_title("Original Audio")

axes[1].plot(
    time, recovered_audio[:points]
)
axes[1].set_title("Reconstructed Audio")

axes[2].plot(
    time,
    audio[:points] - recovered_audio[:points]
)
axes[2].set_title("Reconstruction Error")
axes[2].set_xlabel("Time (s)")

plt.tight_layout()

fig.savefig(
    output_dir / "audio_reconstruction.png",
    dpi=300
)

# ====================================
# 5. 绘制奇异值分布
# ====================================

fig, axes = plt.subplots(
    1, 2, figsize=(12, 4)
)

axes[0].plot(
    watermark_meta["S"], marker="o"
)
axes[0].set_title("Watermark Singular Values")
axes[0].set_xlabel("Index")

axes[1].plot(
    audio_meta["S"], marker="o"
)
axes[1].set_title("Audio Singular Values")
axes[1].set_xlabel("Index")

plt.tight_layout()

fig.savefig(
    output_dir / "singular_values.png",
    dpi=300
)

print("\n全部 DWT-DCT-SVD 变换测试通过！")
print("实验结果保存位置：", output_dir)

plt.show()
