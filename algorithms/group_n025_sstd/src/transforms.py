
import numpy as np
import pywt
from scipy.fft import dct, idct


def dwt_transform(signal, wavelet="haar"):
    """一层离散小波变换。"""
    signal = np.asarray(signal, dtype=np.float64)

    approximation, detail = pywt.dwt(
        signal,
        wavelet,
        mode="periodization"
    )

    return approximation, detail


def idwt_transform(
        approximation, detail,
        wavelet="haar"
):
    """逆离散小波变换。"""
    return pywt.idwt(
        approximation,
        detail,
        wavelet,
        mode="periodization"
    )


def dct_transform(signal):
    """离散余弦变换。"""
    return dct(signal, norm="ortho")


def idct_transform(coefficients):
    """逆离散余弦变换。"""
    return idct(coefficients, norm="ortho")


def svd_transform(matrix):
    """奇异值分解。"""
    return np.linalg.svd(
        matrix,
        full_matrices=False
    )


def isvd_transform(U, S, Vt):
    """根据奇异值重建矩阵。"""
    return (U * S) @ Vt


def vector_to_matrix(vector, rows):
    """向量补零并转换为矩阵。"""
    vector = np.asarray(vector).ravel()

    original_length = len(vector)

    columns = int(
        np.ceil(original_length / rows)
    )

    pad_length = (
        rows * columns - original_length
    )

    padded = np.pad(
        vector,
        (0, pad_length),
        mode="constant"
    )

    matrix = padded.reshape(rows, columns)

    return matrix, original_length


def matrix_to_vector(matrix, original_length):
    """恢复向量并去除补零部分。"""
    return matrix.ravel()[:original_length]


def decompose_watermark(share, wavelet="haar"):
    """
    水印份额分解：
    一层 DWT -> DCT -> SVD。
    """

    share = np.asarray(
        share, dtype=np.float64
    )

    original_shape = share.shape
    vector = share.ravel()

    a1, d1 = dwt_transform(vector, wavelet)

    coefficients = dct_transform(d1)

    rows = max(
        1, int(np.sqrt(len(coefficients)))
    )

    matrix, length = vector_to_matrix(
        coefficients, rows
    )

    U, S, Vt = svd_transform(matrix)

    return {
        "U": U,
        "S": S,
        "Vt": Vt,
        "a1": a1,
        "length": length,
        "shape": original_shape,
        "wavelet": wavelet
    }


def reconstruct_watermark(metadata, S=None):
    """根据奇异值及辅助参数恢复水印份额。"""

    if S is None:
        S = metadata["S"]

    matrix = isvd_transform(
        metadata["U"],
        S,
        metadata["Vt"]
    )

    coefficients = matrix_to_vector(
        matrix,
        metadata["length"]
    )

    d1 = idct_transform(coefficients)

    restored = idwt_transform(
        metadata["a1"],
        d1,
        metadata["wavelet"]
    )

    size = int(np.prod(metadata["shape"]))

    restored = restored[:size]

    return restored.reshape(metadata["shape"])


def decompose_audio(
        audio, rows=64,
        wavelet="haar"
):
    """
    音频分解：
    DWT -> 细节分支DWT -> DCT -> SVD。
    """

    audio = np.asarray(
        audio, dtype=np.float64
    )

    if audio.ndim != 1:
        raise ValueError("音频必须为单声道")

    a1, d1 = dwt_transform(audio, wavelet)

    a2, d2 = dwt_transform(d1, wavelet)

    coefficients = dct_transform(d2)

    matrix, length = vector_to_matrix(
        coefficients, rows
    )

    U, S, Vt = svd_transform(matrix)

    return {
        "U": U,
        "S": S,
        "Vt": Vt,
        "a1": a1,
        "a2": a2,
        "length": length,
        "d1_length": len(d1),
        "audio_length": len(audio),
        "wavelet": wavelet
    }


def reconstruct_audio(metadata, S=None):
    """通过逆变换重建音频。"""

    if S is None:
        S = metadata["S"]

    matrix = isvd_transform(
        metadata["U"],
        S,
        metadata["Vt"]
    )

    coefficients = matrix_to_vector(
        matrix,
        metadata["length"]
    )

    d2 = idct_transform(coefficients)

    d1 = idwt_transform(
        metadata["a2"],
        d2,
        metadata["wavelet"]
    )

    d1 = d1[:metadata["d1_length"]]

    audio = idwt_transform(
        metadata["a1"],
        d1,
        metadata["wavelet"]
    )

    return audio[:metadata["audio_length"]]
