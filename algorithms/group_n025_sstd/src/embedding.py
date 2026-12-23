
import numpy as np

from src.encryption import encrypt
from src.secret_sharing import split_secret
from src.transforms import (
    decompose_watermark,
    decompose_audio,
    reconstruct_audio
)


def embed_single_share(audio, share, alpha=1.0,
                       wavelet="haar"):
    """
    将单张秘密共享份额嵌入一段音频。

    对应论文公式（18）~（24）。
    """

    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha必须为正数")

    audio = np.asarray(
        audio, dtype=np.float64
    )

    share = np.asarray(share)

    if audio.ndim != 1:
        raise ValueError("音频必须为单声道")

    # =====================================
    # 1. 水印份额分解
    # =====================================

    wm_meta = decompose_watermark(
        share, wavelet=wavelet
    )

    s_w = wm_meta["S"]

    # 水印奇异值数量
    rows = len(s_w)

    # =====================================
    # 2. 确定音频有效长度
    # =====================================

    # 两次DWT后，音频长度变为原来的1/4
    # 保证DCT向量可以整除矩阵行数
    unit = 4 * rows

    used_length = (
        len(audio) // unit
    ) * unit

    if used_length < 4 * rows * rows:
        raise ValueError(
            "音频长度不足，无法容纳水印奇异值"
        )

    audio_part = audio[:used_length]

    # =====================================
    # 3. 音频DWT-DCT-SVD分解
    # =====================================

    audio_meta = decompose_audio(
        audio_part,
        rows=rows,
        wavelet=wavelet
    )

    s_a = audio_meta["S"]

    if len(s_a) != len(s_w):
        raise ValueError(
            "音频与水印奇异值数量不一致"
        )

    # =====================================
    # 4. 水印奇异值归一化
    # 对应论文公式（18）
    # =====================================

    s_max = float(np.max(s_w))

    if s_max <= 0:
        raise ValueError("水印奇异值全部为零")

    s_normalized = s_w / s_max

    # =====================================
    # 5. 音频奇异值均值
    # 对应论文公式（19）
    # =====================================

    audio_mean = float(np.mean(s_a))

    # =====================================
    # 6. 奇异值嵌入
    # 对应论文公式（20）
    # =====================================

    s_embedded = (
        audio_mean
        + alpha * s_normalized
    )

    # =====================================
    # 7. 逆变换重建音频
    # 对应论文公式（21）~（24）
    # =====================================

    embedded_part = reconstruct_audio(
        audio_meta,
        S=s_embedded
    )

    # 保留未参与嵌入的音频尾部
    watermarked_audio = audio.copy()

    watermarked_audio[:used_length] = (
        embedded_part
    )

    # =====================================
    # 8. 保存提取所需辅助参数
    # =====================================

    metadata = {
        "alpha": float(alpha),
        "audio_mean": audio_mean,
        "s_max": s_max,
        "rows": rows,
        "used_length": used_length,
        "segment_length": len(audio),
        "wavelet": wavelet,

        "watermark": {
            "U": wm_meta["U"],
            "Vt": wm_meta["Vt"],
            "a1": wm_meta["a1"],
            "length": wm_meta["length"],
            "shape": wm_meta["shape"],
            "wavelet": wavelet
        }
    }

    # 注意：不保存原始水印奇异值S

    return watermarked_audio, metadata


def embed_watermark(audio, watermark,
                    alpha=1.0,
                    k=2, n=4,
                    key1=173, key2=91,
                    seed=42,
                    wavelet="haar"):
    """
    完整SS-TD音频水印嵌入流程。

    GRP + XOR
    -> Shamir秘密共享
    -> 音频分段
    -> DWT-DCT-SVD水印嵌入
    """

    audio = np.asarray(
        audio, dtype=np.float64
    )

    watermark = np.asarray(
        watermark, dtype=np.uint8
    )

    if audio.ndim != 1:
        raise ValueError("音频必须为单声道")

    if watermark.ndim != 2:
        raise ValueError("水印必须为灰度图像")

    # 1. GRP与XOR加密
    encrypted = encrypt(
        watermark, key1, key2
    )

    # 2. 生成秘密共享份额
    shares = split_secret(
        encrypted,
        k=k,
        n=n,
        seed=seed
    )

    # 3. 将音频划分为n段
    boundaries = np.linspace(
        0,
        len(audio),
        n + 1,
        dtype=np.int64
    )

    watermarked_audio = audio.copy()

    segment_metadata = []

    # 4. 每段音频嵌入一张份额
    for i in range(n):

        start = int(boundaries[i])
        end = int(boundaries[i + 1])

        segment = audio[start:end]

        marked_segment, meta = (
            embed_single_share(
                segment,
                shares[i],
                alpha=alpha,
                wavelet=wavelet
            )
        )

        watermarked_audio[start:end] = (
            marked_segment
        )

        meta["start"] = start
        meta["end"] = end
        meta["share_index"] = i + 1

        segment_metadata.append(meta)

    # 5. 保存完整提取参数
    metadata = {
        "k": k,
        "n": n,
        "key1": key1,
        "key2": key2,
        "alpha": float(alpha),
        "audio_length": len(audio),
        "watermark_shape": watermark.shape,
        "segments": segment_metadata
    }

    return watermarked_audio, metadata
