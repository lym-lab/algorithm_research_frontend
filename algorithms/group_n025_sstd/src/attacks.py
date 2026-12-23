
from pathlib import Path
from tempfile import TemporaryDirectory
from math import gcd
import subprocess

import numpy as np
import soundfile as sf
import imageio_ffmpeg

from scipy.signal import butter, sosfiltfilt
from scipy.signal import resample_poly


# 自动获取已经安装成功的FFmpeg
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


# =====================================
# 1. 高斯白噪声攻击
# =====================================

def gaussian_noise(audio, snr_db=30, seed=42):
    """
    添加指定信噪比的高斯白噪声。
    snr_db越低，噪声越强。
    """

    audio = np.asarray(audio, dtype=np.float64)

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        0, 1, size=audio.shape
    )

    signal_power = np.mean(audio ** 2)
    noise_power = np.mean(noise ** 2)

    target_noise_power = (
        signal_power / (10 ** (snr_db / 10))
    )

    noise = noise * np.sqrt(
        target_noise_power / noise_power
    )

    return audio + noise


# =====================================
# 2. 低通滤波攻击
# =====================================

def lowpass_filter(audio, sr, cutoff=8000,
                   order=6):
    """
    使用Butterworth低通滤波器。
    cutoff为截止频率，单位Hz。
    """

    audio = np.asarray(audio, dtype=np.float64)

    if not 0 < cutoff < sr / 2:
        raise ValueError("截止频率不合法")

    sos = butter(
        order,
        cutoff,
        btype="lowpass",
        fs=sr,
        output="sos"
    )

    return sosfiltfilt(sos, audio)


# =====================================
# 3. 重采样攻击
# =====================================

def resampling_attack(audio, sr,
                      target_sr=22050):
    """
    先降低采样率，再恢复原采样率。
    """

    audio = np.asarray(audio, dtype=np.float64)

    if target_sr <= 0:
        raise ValueError("目标采样率必须为正数")

    divisor = gcd(sr, target_sr)

    # 降低采样率
    downsampled = resample_poly(
        audio,
        target_sr // divisor,
        sr // divisor
    )

    # 恢复原采样率
    restored = resample_poly(
        downsampled,
        sr // divisor,
        target_sr // divisor
    )

    return restored


# =====================================
# 4. 回声攻击
# =====================================

def echo_attack(audio, sr,
                delay_ms=100,
                decay=0.3):
    """
    delay_ms：回声延迟，单位毫秒。
    decay：回声衰减系数。
    """

    audio = np.asarray(audio, dtype=np.float64)

    delay_samples = int(
        sr * delay_ms / 1000
    )

    if delay_samples <= 0:
        raise ValueError("回声延迟必须为正数")

    attacked = audio.copy()

    if delay_samples < len(audio):

        attacked[delay_samples:] += (
            decay * audio[:-delay_samples]
        )

    return attacked


# =====================================
# 5. 幅度缩放攻击
# =====================================

def amplitude_scaling(audio, gain=0.8):
    """模拟音量调整。"""

    audio = np.asarray(audio, dtype=np.float64)

    if gain <= 0:
        raise ValueError("增益必须为正数")

    return audio * gain


# =====================================
# 6. 显式削波
# =====================================

def clipping_attack(audio, threshold=0.8):
    """模拟幅度截断。"""

    if not 0 < threshold <= 1:
        raise ValueError("削波阈值不合法")

    return np.clip(
        audio,
        -threshold,
        threshold
    )


# =====================================
# 7. FFmpeg调用工具
# =====================================

def run_ffmpeg(args):

    command = [
        FFMPEG,
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-y",
        *args
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        check=False,
        timeout=120
    )

    if result.returncode != 0:

        message = result.stderr.decode(
            "utf-8",
            errors="replace"
        )

        raise RuntimeError(
            f"FFmpeg运行失败：{message}"
        )


# =====================================
# 8. MP3/AAC压缩攻击
# =====================================

def compression_attack(
        audio, sr,
        codec="mp3",
        bitrate=128):
    """
    将音频编码为MP3或AAC，
    然后解码回浮点WAV。

    使用临时目录避免文件堆积。
    """

    audio = np.asarray(audio, dtype=np.float64)

    if codec not in ("mp3", "aac"):
        raise ValueError("不支持的编码格式")

    with TemporaryDirectory(
            prefix="sstd_attack_") as temp:

        temp_dir = Path(temp)

        input_path = temp_dir / "input.wav"
        output_path = temp_dir / "decoded.wav"

        # 浮点输入避免引入额外PCM16量化
        sf.write(
            input_path,
            audio,
            sr,
            subtype="FLOAT"
        )

        if codec == "mp3":

            compressed_path = (
                temp_dir / "compressed.mp3"
            )

            encoder = "libmp3lame"

        else:

            compressed_path = (
                temp_dir / "compressed.m4a"
            )

            encoder = "aac"

        # 有损音频编码
        run_ffmpeg([
            "-i", str(input_path),
            "-c:a", encoder,
            "-b:a", f"{bitrate}k",
            str(compressed_path)
        ])

        # 解码回浮点WAV
        run_ffmpeg([
            "-i", str(compressed_path),
            "-ar", str(sr),
            "-ac", "1",
            "-c:a", "pcm_f32le",
            str(output_path)
        ])

        decoded, decoded_sr = sf.read(
            output_path,
            dtype="float64"
        )

        if decoded_sr != sr:
            raise ValueError("解码采样率不一致")

        return decoded


# =====================================
# 9. 多次有损压缩
# =====================================

def repeated_compression(
        audio, sr,
        codec="mp3",
        bitrate=128,
        times=3):
    """
    连续执行多轮压缩和解码。
    模拟反复转码与传播。
    """

    if times < 1:
        raise ValueError("压缩次数必须大于0")

    attacked = np.asarray(
        audio,
        dtype=np.float64
    ).copy()

    for _ in range(times):

        attacked = compression_attack(
            attacked,
            sr,
            codec=codec,
            bitrate=bitrate
        )

    return attacked


# =====================================
# 10. 音频长度匹配
# =====================================

def match_length(audio, target_length):
    """
    对较长音频进行尾部截断；
    对较短音频进行尾部补零。

    注意：这里只修正长度，
    不代表已经解决时间同步问题。
    """

    audio = np.asarray(
        audio,
        dtype=np.float64
    )

    if len(audio) >= target_length:

        return audio[:target_length]

    return np.pad(
        audio,
        (0, target_length - len(audio)),
        mode="constant"
    )
