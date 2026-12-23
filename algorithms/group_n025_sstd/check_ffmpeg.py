
from pathlib import Path
import subprocess

import imageio_ffmpeg
import soundfile as sf
import numpy as np


# =====================================
# 1. 获取FFmpeg路径和版本
# =====================================

ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

print("=" * 60)
print("SS-TD FFmpeg环境与音频压缩功能测试")
print("=" * 60)

print("FFmpeg路径：", ffmpeg)

print(
    "FFmpeg版本：",
    imageio_ffmpeg.get_ffmpeg_version()
)


# =====================================
# 2. 设置文件路径
# =====================================

root = Path(__file__).resolve().parent

input_path = (
    root / "data" / "audio"
    / "test_audio.wav"
)

output_dir = (
    root / "results" / "ffmpeg_test"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

if not input_path.exists():
    raise FileNotFoundError(
        "未找到test_audio.wav"
    )

original, sr = sf.read(input_path)

print("\n原始音频采样率：", sr)
print("原始音频采样点：", len(original))
print("原始音频时长：", len(original) / sr)


# =====================================
# 3. 定义FFmpeg调用函数
# =====================================

def run_ffmpeg(args):

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        *args
    ]

    subprocess.run(
        command,
        check=True
    )


# =====================================
# 4. 测试MP3压缩
# =====================================

mp3_path = output_dir / "compressed.mp3"

run_ffmpeg([
    "-i", str(input_path),
    "-c:a", "libmp3lame",
    "-b:a", "128k",
    str(mp3_path)
])

print("\nMP3压缩成功！")


# =====================================
# 5. MP3解码为WAV
# =====================================

mp3_wav = output_dir / "decoded_mp3.wav"

run_ffmpeg([
    "-i", str(mp3_path),
    "-ar", str(sr),
    "-ac", "1",
    "-c:a", "pcm_s16le",
    str(mp3_wav)
])

print("MP3解码成功！")


# =====================================
# 6. 测试AAC压缩
# =====================================

aac_path = output_dir / "compressed.m4a"

run_ffmpeg([
    "-i", str(input_path),
    "-c:a", "aac",
    "-b:a", "128k",
    str(aac_path)
])

print("\nAAC压缩成功！")


# =====================================
# 7. AAC解码为WAV
# =====================================

aac_wav = output_dir / "decoded_aac.wav"

run_ffmpeg([
    "-i", str(aac_path),
    "-ar", str(sr),
    "-ac", "1",
    "-c:a", "pcm_s16le",
    str(aac_wav)
])

print("AAC解码成功！")


# =====================================
# 8. 检查解码音频
# =====================================

for name, path in [
    ("MP3", mp3_wav),
    ("AAC", aac_wav)
]:

    audio, sample_rate = sf.read(path)

    assert sample_rate == sr
    assert len(audio) > 0
    assert np.all(np.isfinite(audio))

    print("\n音频类型：", name)
    print("采样率：", sample_rate)
    print("采样点数量：", len(audio))
    print("音频时长：", len(audio) / sample_rate)
    print(
        "与原音频采样点数量差：",
        len(audio) - len(original)
    )


# =====================================
# 9. 输出文件大小
# =====================================

print("\n文件大小对比：")

for path in [
    input_path,
    mp3_path,
    aac_path,
    mp3_wav,
    aac_wav
]:

    size = path.stat().st_size / 1024

    print(f"{path.name}: {size:.2f} KB")


print("\n" + "=" * 60)
print("FFmpeg环境测试通过！")
print("MP3与AAC压缩解码功能均正常！")
print("实验文件保存位置：", output_dir)
print("=" * 60)
