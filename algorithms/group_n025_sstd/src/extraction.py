
import numpy as np

from src.transforms import (
    decompose_audio,
    reconstruct_watermark
)

from src.encryption import decrypt
from src.secret_sharing import recover_secret


def extract_single_share(
        watermarked_audio,
        metadata,
        return_float=False):
    """
    从一段音频中提取秘密共享份额。

    对应论文公式（25）~（30）。
    """

    watermarked_audio = np.asarray(
        watermarked_audio,
        dtype=np.float64
    )

    alpha = metadata["alpha"]
    audio_mean = metadata["audio_mean"]
    s_max = metadata["s_max"]

    rows = metadata["rows"]

    used_length = metadata["used_length"]

    wavelet = metadata["wavelet"]

    if len(watermarked_audio) < used_length:
        raise ValueError("输入音频长度不足")

    audio_part = (
        watermarked_audio[:used_length]
    )

    # =====================================
    # 1. 带水印音频分解
    # 对应论文公式（25）~（28）
    # =====================================

    audio_meta = decompose_audio(
        audio_part,
        rows=rows,
        wavelet=wavelet
    )

    s_extracted = audio_meta["S"]

    # =====================================
    # 2. 恢复归一化水印奇异值
    # 对应论文公式（29）
    # =====================================

    s_normalized = (
        s_extracted - audio_mean
    ) / alpha

    # =====================================
    # 3. 水印奇异值反归一化
    # 对应论文公式（30）
    # =====================================

    s_recovered = (
        s_normalized * s_max
    )

    # =====================================
    # 4. 水印份额逆变换
    # =====================================

    recovered_float = reconstruct_watermark(
        metadata["watermark"],
        S=s_recovered
    )

    if return_float:
        return recovered_float

    # =====================================
    # 5. 恢复有限域整数
    # =====================================

    recovered_share = np.clip(
        np.rint(recovered_float),
        0,
        256
    ).astype(np.uint16)

    return recovered_share


def extract_watermark(
        watermarked_audio,
        metadata,
        selected_indices=None,
        return_details=False):
    """
    完整SS-TD水印提取与解密流程。
    """

    watermarked_audio = np.asarray(
        watermarked_audio,
        dtype=np.float64
    )

    k = metadata["k"]
    n = metadata["n"]

    key1 = metadata["key1"]
    key2 = metadata["key2"]

    if len(watermarked_audio) != (
        metadata["audio_length"]
    ):
        raise ValueError(
            "音频长度发生变化，需要先完成对齐"
        )

    # 默认选择前k张份额
    if selected_indices is None:
        selected_indices = list(
            range(1, k + 1)
        )

    if len(selected_indices) < k:
        raise ValueError("秘密份额数量不足")

    if len(set(selected_indices)) != len(
        selected_indices
    ):
        raise ValueError("份额编号重复")

    if any(
        index < 1 or index > n
        for index in selected_indices
    ):
        raise ValueError("份额编号不合法")

    recovered_shares = []

    # =====================================
    # 1. 从指定音频片段提取份额
    # =====================================

    for index in selected_indices:

        segment_meta = (
            metadata["segments"][index - 1]
        )

        start = segment_meta["start"]
        end = segment_meta["end"]

        segment = watermarked_audio[start:end]

        share = extract_single_share(
            segment,
            segment_meta
        )

        recovered_shares.append(share)

    recovered_shares = np.stack(
        recovered_shares
    )

    # =====================================
    # 2. Lagrange插值恢复加密水印
    # =====================================

    encrypted = recover_secret(
        recovered_shares,
        selected_indices,
        k=k
    )

    # 原始加密像素只能取0~255。
    # 如果恢复出256，说明存在恢复错误。
    invalid_count = int(
        np.count_nonzero(encrypted == 256)
    )

    # 为保持输出图像可显示，将异常256映射为0。
    # 必须在实验结果中记录异常数量。
    encrypted_uint8 = (
        encrypted % 256
    ).astype(np.uint8)

    # =====================================
    # 3. XOR解密与逆GRP置乱
    # =====================================

    recovered_watermark = decrypt(
        encrypted_uint8,
        key1,
        key2
    )

    if return_details:
        return recovered_watermark, {
            "recovered_shares": recovered_shares,
            "selected_indices": selected_indices,
            "invalid_pixel_count": invalid_count
        }

    return recovered_watermark
