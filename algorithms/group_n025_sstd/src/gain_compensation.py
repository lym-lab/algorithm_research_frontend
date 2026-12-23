
import numpy as np


def rms(audio):
    """计算音频的均方根幅度。"""

    audio = np.asarray(
        audio,
        dtype=np.float64
    )

    if audio.size == 0:
        raise ValueError("音频不能为空")

    if not np.all(np.isfinite(audio)):
        raise ValueError("音频包含非法数值")

    return float(
        np.sqrt(np.mean(audio ** 2))
    )


def estimate_gain(attacked_audio,
                  reference_rms):
    """
    根据参考RMS估计未知音量缩放系数。
    不需要真实攻击增益。
    """

    current_rms = rms(attacked_audio)

    if not np.isfinite(reference_rms):
        raise ValueError("参考RMS不合法")

    if reference_rms <= 1e-12:
        raise ValueError("参考音频接近静音")

    if current_rms <= 1e-12:
        raise ValueError("接收音频接近静音")

    gain = current_rms / reference_rms

    return float(gain)


def compensate_gain(attacked_audio,
                    reference_rms):
    """
    估计并补偿音频幅度变化。
    返回补偿后音频与估计增益。
    """

    attacked_audio = np.asarray(
        attacked_audio,
        dtype=np.float64
    )

    estimated_gain = estimate_gain(
        attacked_audio,
        reference_rms
    )

    corrected_audio = (
        attacked_audio / estimated_gain
    )

    return corrected_audio, estimated_gain
