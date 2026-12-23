
import numpy as np


def snr(original, watermarked):
    """音频信噪比，单位dB。"""

    x = np.asarray(original, dtype=np.float64)
    y = np.asarray(watermarked, dtype=np.float64)

    if x.shape != y.shape:
        raise ValueError("音频尺寸不一致")

    signal_power = np.sum(x ** 2)
    noise_power = np.sum((x - y) ** 2)

    if noise_power == 0:
        return float("inf")

    if signal_power == 0:
        return float("-inf")

    return float(
        10 * np.log10(signal_power / noise_power)
    )


def ber(original, recovered):
    """比特错误率，返回0~1之间的小数。"""

    a = np.asarray(original, dtype=np.uint8)
    b = np.asarray(recovered, dtype=np.uint8)

    if a.shape != b.shape:
        raise ValueError("水印尺寸不一致")

    a_bits = np.unpackbits(a.ravel())
    b_bits = np.unpackbits(b.ravel())

    return float(np.mean(a_bits != b_bits))


def nc(original, recovered):
    """归一化相关性。"""

    a = np.asarray(original, dtype=np.float64)
    b = np.asarray(recovered, dtype=np.float64)

    if a.shape != b.shape:
        raise ValueError("水印尺寸不一致")

    a = a.ravel()
    b = b.ravel()

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator == 0:
        return float("nan")

    return float(
        np.dot(a, b) / denominator
    )


def psnr(original, recovered):
    """图像峰值信噪比。"""

    a = np.asarray(original, dtype=np.float64)
    b = np.asarray(recovered, dtype=np.float64)

    if a.shape != b.shape:
        raise ValueError("水印尺寸不一致")

    mse = np.mean((a - b) ** 2)

    if mse == 0:
        return float("inf")

    return float(
        10 * np.log10(255 ** 2 / mse)
    )


def pixel_accuracy(original, recovered):
    """像素恢复准确率。"""

    original = np.asarray(original)
    recovered = np.asarray(recovered)

    if original.shape != recovered.shape:
        raise ValueError("水印尺寸不一致")

    return float(
        np.mean(original == recovered)
    )


def capacity(watermark, duration):
    """名义水印容量，单位bps。"""

    if duration <= 0:
        raise ValueError("音频时长必须大于0")

    return float(
        watermark.size * 8 / duration
    )


def entropy(image):
    """图像信息熵。"""

    values = np.asarray(
        image, dtype=np.int64
    ).ravel()

    counts = np.bincount(values)

    probabilities = (
        counts[counts > 0] / counts.sum()
    )

    return float(
        -np.sum(
            probabilities
            * np.log2(probabilities)
        )
    )


def evaluate(
        original_audio,
        watermarked_audio,
        original_watermark,
        recovered_watermark,
        sample_rate):

    duration = (
        len(original_audio) / sample_rate
    )

    return {
        "SNR": snr(
            original_audio,
            watermarked_audio
        ),

        "BER": ber(
            original_watermark,
            recovered_watermark
        ),

        "NC": nc(
            original_watermark,
            recovered_watermark
        ),

        "PSNR": psnr(
            original_watermark,
            recovered_watermark
        ),

        "PixelAccuracy": pixel_accuracy(
            original_watermark,
            recovered_watermark
        ),

        "Capacity": capacity(
            original_watermark,
            duration
        )
    }
