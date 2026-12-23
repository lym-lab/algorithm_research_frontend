
from pathlib import Path

import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

from src.attacks import (
    gaussian_noise,
    lowpass_filter,
    resampling_attack,
    echo_attack,
    amplitude_scaling,
    compression_attack,
    match_length
)

from src.metrics import snr


ROOT = Path(__file__).resolve().parent

output_dir = ROOT / "results" / "attacks_demo"

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================
# 1. 读取原始测试音频
# =====================================

audio, sr = sf.read(
    ROOT / "data" / "audio" / "test_audio.wav"
)

print("=" * 60)
print("SS-TD 音频攻击模块功能测试")
print("=" * 60)

print("采样率：", sr)
print("原始采样点：", len(audio))


# =====================================
# 2. 定义测试攻击
# =====================================

cases = [
    (
        "Gaussian Noise",
        lambda: gaussian_noise(
            audio, snr_db=30
        )
    ),
    (
        "Lowpass 8kHz",
        lambda: lowpass_filter(
            audio, sr, cutoff=8000
        )
    ),
    (
        "Resampling 16kHz",
        lambda: resampling_attack(
            audio, sr, target_sr=16000
        )
    ),
    (
        "Echo",
        lambda: echo_attack(
            audio, sr,
            delay_ms=100,
            decay=0.3
        )
    ),
    (
        "Gain 0.8",
        lambda: amplitude_scaling(
            audio, gain=0.8
        )
    ),
    (
        "MP3 128kbps",
        lambda: compression_attack(
            audio, sr,
            codec="mp3",
            bitrate=128
        )
    ),
    (
        "AAC 128kbps",
        lambda: compression_attack(
            audio, sr,
            codec="aac",
            bitrate=128
        )
    )
]

results = [
    ("Original", audio)
]


# =====================================
# 3. 执行全部测试
# =====================================

for name, function in cases:

    attacked_raw = function()

    length_difference = (
        len(attacked_raw) - len(audio)
    )

    attacked = match_length(
        attacked_raw,
        len(audio)
    )

    assert np.all(np.isfinite(attacked))
    assert attacked.shape == audio.shape

    value = snr(audio, attacked)

    print("\n攻击类型：", name)
    print("原始长度差：", length_difference)
    print("处理后长度：", len(attacked))
    print("攻击信噪比：", round(value, 4), "dB")
    print("峰值：", np.max(np.abs(attacked)))
    print("测试结果：通过")

    filename = (
        name.lower()
        .replace(" ", "_")
    )

    sf.write(
        output_dir / f"{filename}.wav",
        attacked,
        sr,
        subtype="FLOAT"
    )

    results.append(
        (name, attacked)
    )


# =====================================
# 4. 绘制波形对比图
# =====================================

fig, axes = plt.subplots(
    4, 2, figsize=(14, 12)
)

# 展示第1秒附近的20毫秒
# 避免回声尚未出现

start = sr
points = int(sr * 0.02)

time_axis = (
    np.arange(start, start + points) / sr
)

for ax, (name, signal) in zip(
        axes.ravel(), results):

    ax.plot(
        time_axis,
        signal[start:start + points]
    )

    ax.set_title(name)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    output_dir / "attack_waveforms.png",
    dpi=300,
    bbox_inches="tight"
)


print("\n" + "=" * 60)
print("全部音频攻击模块测试通过！")
print("结果保存位置：", output_dir)
print("=" * 60)

plt.show()
