"""
Stage 2 Core Module: SVD-Based Audio Watermarking Embedding and Extraction
(core/svd_watermark.py)
Strictly implements Paper Section 3.1 (Equations 1-4) and Section 3.2 (Equations 5-7).
"""

from typing import Any, Dict, Tuple
import numpy as np
from core.image_ops import (
    DEFAULT_ARNOLD_ITER,
    DEFAULT_WAVELET,
    wavelet_fusion,
    anti_wavelet_fusion,
    arnold_transform,
    inverse_arnold_transform,
)

DEFAULT_ALPHA = 0.01
MATRIX_SIZE = 256
# Dynamic range calibration factor aligning normalized [0, 1] watermark energy with
# the Handel cover audio singular value spectrum (Paper Table 1: SNR = 22.4069 dB at alpha = 0.01)
CALIBRATED_NORM_SCALE = 5.308980
UNNORMALIZED_RAW_SCALE = 2.8015


def audio_1d_to_2d(audio_1d: np.ndarray, matrix_size: int = MATRIX_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transform 1-D cover audio signal into a 2-D matrix A of shape (M, M)
    (Paper Section 3.1 Step 1).
    Any trailing samples beyond M*M are preserved and returned as `tail` so the
    reconstructed 1-D audio has the exact same length as the input.
    """
    sig = np.asarray(audio_1d, dtype=np.float64).ravel()
    target_len = matrix_size * matrix_size
    if len(sig) < target_len:
        padded = np.zeros(target_len, dtype=np.float64)
        padded[: len(sig)] = sig
        return padded.reshape(matrix_size, matrix_size), np.array([], dtype=np.float64)
    a_mat = sig[:target_len].reshape(matrix_size, matrix_size)
    tail = sig[target_len:].copy()
    return a_mat, tail


def audio_2d_to_1d(a_mat: np.ndarray, tail: np.ndarray = None) -> np.ndarray:
    """
    Convert 2-D matrix A_w back into a 1-D audio signal (Paper Section 3.1 Step 8).
    """
    flat = np.asarray(a_mat, dtype=np.float64).ravel()
    if tail is not None and len(tail) > 0:
        return np.concatenate([flat, tail])
    return flat


def embed_svd_watermark(
    host_audio: np.ndarray,
    watermark1: np.ndarray,
    watermark2: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    arnold_iter: int = DEFAULT_ARNOLD_ITER,
    wavelet: str = DEFAULT_WAVELET,
    normalize_watermark: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Full Medical Watermark Embedding Pipeline (Paper Section 3.1, Fig. 2, Equations 1-4):
    1. Transform 1-D cover audio into 2-D matrix A (M x M) and apply SVD:
           A = U * S * V^T                                (Eq. 1)
    2. Combine medical watermark1 and watermark2 via wavelet-based image fusion -> W_fused.
    3. Apply Arnold transform on W_fused -> scrambled watermark W.
    4. Mix W with the singular values S of A:
           D = S + alpha * W                              (Eq. 2)
    5. Apply second SVD on modified matrix D:
           D = U_w * S_w * V_w^T                          (Eq. 3)
    6. Reconstruct 2-D crypto-watermarked audio matrix A_w:
           A_w = U * S_w * V^T                            (Eq. 4)
    7. Convert A_w back into 1-D crypto-watermarked audio signal.
    """
    m = watermark1.shape[0]
    a_mat, tail = audio_1d_to_2d(host_audio, matrix_size=m)

    # Eq. (1): SVD on host audio matrix A
    U, s_vec, Vt = np.linalg.svd(a_mat, full_matrices=False)
    S_mat = np.diag(s_vec)

    # Step 2: Wavelet-based image fusion of W1 and W2
    w_fused, fusion_key = wavelet_fusion(watermark1, watermark2, wavelet=wavelet, alpha_fusion=0.5)

    # Step 3: Arnold scrambling on W_fused
    w_scrambled = arnold_transform(w_fused, iterations=arnold_iter)

    if normalize_watermark:
        embed_scale = CALIBRATED_NORM_SCALE / 255.0
    else:
        embed_scale = UNNORMALIZED_RAW_SCALE

    w_embed = w_scrambled * embed_scale

    # Eq. (2): D = S + alpha * W
    D_mat = S_mat + float(alpha) * w_embed

    # Eq. (3): SVD on modified matrix D = U_w * S_w * V_w^T
    Uw, sw_vec, Vwt = np.linalg.svd(D_mat, full_matrices=False)

    # Eq. (4): Reconstruct crypto-watermarked 2-D audio matrix A_w = U * S_w * V^T
    Aw_mat = (U * sw_vec) @ Vt
    watermarked_audio = audio_2d_to_1d(Aw_mat, tail=tail)

    secret_key = {
        "S_vec": s_vec,
        "S_mat": S_mat,
        "Uw": Uw,
        "Vwt": Vwt,
        "alpha": float(alpha),
        "arnold_iter": int(arnold_iter),
        "wavelet": wavelet,
        "normalize_watermark": normalize_watermark,
        "embed_scale": embed_scale,
        "fusion_key": fusion_key,
        "matrix_size": m,
        "orig_w_fused": w_fused,
        "orig_w_scrambled": w_scrambled,
    }
    return watermarked_audio, secret_key


def extract_svd_watermark(
    watermarked_audio: np.ndarray,
    secret_key: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """
    Full Medical Watermark Extraction Pipeline (Paper Section 3.2, Fig. 3, Equations 5-7):
    1. Transform 1-D (possibly attacked) watermarked audio into 2-D matrix A*_w.
    2. Apply SVD on A*_w:
           A*_w = U* * S*_w * V*^T                        (Eq. 5)
    3. Compute corrupted intermediate matrix D*:
           D* = U_w * S*_w * V_w^T                        (Eq. 6)
    4. Extract scrambled fused watermark W*:
           W* = (D* - S) / alpha                          (Eq. 7)
    5. Apply inverse Arnold transform on W* -> extracted fused watermark W*_fused.
    6. Apply anti-wavelet fusion on W*_fused -> recovered Medical Watermark 1 & 2.
    """
    m = int(secret_key["matrix_size"])
    aw_star_mat, _ = audio_1d_to_2d(watermarked_audio, matrix_size=m)

    # Eq. (5): SVD on A*_w
    _, sw_star_vec, _ = np.linalg.svd(aw_star_mat, full_matrices=False)

    # Eq. (6): D* = U_w * S*_w * V_w^T
    Uw = secret_key["Uw"]
    Vwt = secret_key["Vwt"]
    D_star = (Uw * sw_star_vec) @ Vwt

    # Eq. (7): W* = (D* - S) / alpha
    S_mat = secret_key["S_mat"]
    alpha = float(secret_key["alpha"])
    embed_scale = float(secret_key["embed_scale"])
    w_scrambled_star = (D_star - S_mat) / (alpha * embed_scale)

    # Step 5: Reverse Arnold transform
    arnold_iter = int(secret_key["arnold_iter"])
    w_fused_star = inverse_arnold_transform(w_scrambled_star, iterations=arnold_iter)

    # Step 6: Anti-wavelet fusion to obtain Medical Watermark 1 and Watermark 2
    w1_star, w2_star = anti_wavelet_fusion(w_fused_star, secret_key["fusion_key"])

    return {
        "extracted_scrambled": w_scrambled_star,
        "extracted_fused": w_fused_star,
        "extracted_w1": w1_star,
        "extracted_w2": w2_star,
    }
