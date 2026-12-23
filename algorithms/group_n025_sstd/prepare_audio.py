
from pathlib import Path
import numpy as np
import soundfile as sf

root = Path(__file__).resolve().parent

audio_dir = root / "data" / "audio"

audio_dir.mkdir(
    parents=True,
    exist_ok=True
)

# 与原论文保持相同采样率
sample_rate = 44100

# 音频时长10秒
duration = 10

t = np.arange(
    sample_rate * duration
) / sample_rate

# 生成多频率混合信号
audio = (
    0.35 * np.sin(2 * np.pi * 440 * t)
    + 0.20 * np.sin(2 * np.pi * 880 * t)
    + 0.10 * np.sin(2 * np.pi * 1760 * t)
    + 0.05 * np.sin(2 * np.pi * 8000 * t)
)

# 加入幅度变化
envelope = (
    0.6 + 0.4 * np.sin(2 * np.pi * 0.5 * t)
)

audio = audio * envelope

# 避免音频幅度超出有效范围
audio = 0.8 * audio / np.max(np.abs(audio))

output_path = audio_dir / "test_audio.wav"

sf.write(
    output_path,
    audio,
    sample_rate,
    subtype="PCM_16"
)

print("=" * 50)
print("测试音频生成成功！")
print("采样率：", sample_rate)
print("时长：", duration, "秒")
print("采样点数量：", len(audio))
print("音频保存路径：", output_path)
print("=" * 50)
