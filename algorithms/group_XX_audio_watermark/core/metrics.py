"""
Implement Stage 2 Audio & Image Quality Metrics Library (core/metrics.py)
Strictly follows Paper Section 5.1 Equations (8) - (12):
- Equation (8)  : Signal-to-Noise Ratio (SNR, dB)
- Equation (9)  : Segmental Signal-to-Noise Ratio (SNRseg, dB)
- Equation (10) : Log-Likelihood Ratio (LLR, LPC-based)
- Equation (11) : Spectral Distortion (SD, dB)
- Equation (12) : Correlation Coefficient (Cr)
"""

from typing import Dict, Tuple
import numpy as np
from scipy.linalg import toeplitz, solve_toeplitz
from core.image_ops import compute_cr


def compute_snr(host_audio: np.ndarray, test_audio: np.ndarray) -> float:
    """
    Paper Equation (8): Signal-to-Noise Ratio (SNR in dB)
        SNR = 10 * log10( sum(x(i)^2) / sum((x(i) - y(i))^2) )
    """
    x = np.asarray(host_audio, dtype=np.float64).ravel()
    y = np.asarray(test_audio, dtype=np.float64).ravel()
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    sig_power = np.sum(x ** 2)
    noise_power = np.sum((x - y) ** 2)
    if noise_power < 1e-30:
        return 100.0
    return float(10.0 * np.log10(sig_power / noise_power))


def compute_snrseg(host_audio: np.ndarray, test_audio: np.ndarray, segment_length: int = 256) -> float:
    """
    Paper Equation (9): Segmental Signal-to-Noise Ratio (SNRseg in dB)
        SNRseg = (10 / M) * sum_{m=0}^{M-1} log10( sum_{i=Nm}^{Nm+L-1} x(i)^2 / sum_{i=Nm}^{Nm+L-1} (x(i) - y(i))^2 )
    """
    x = np.asarray(host_audio, dtype=np.float64).ravel()
    y = np.asarray(test_audio, dtype=np.float64).ravel()
    n = min(len(x), len(y))
    m_segs = n // segment_length
    if m_segs == 0:
        return compute_snr(x, y)

    x_frames = x[: m_segs * segment_length].reshape(m_segs, segment_length)
    y_frames = y[: m_segs * segment_length].reshape(m_segs, segment_length)

    num = np.sum(x_frames ** 2, axis=1)
    den = np.sum((x_frames - y_frames) ** 2, axis=1) + 1e-30
    frame_snr = 10.0 * np.log10(num / den)
    frame_snr = np.clip(frame_snr, -40.0, 80.0)
    return float(np.mean(frame_snr))


def _lpc_autocorr(frame: np.ndarray, order: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute LPC coefficient vector a = [1, a_1, ..., a_p] and autocorrelation matrix R
    using Levinson-Durbin recursion on a windowed audio frame.
    """
    w_frame = frame * np.hamming(len(frame))
    r = np.correlate(w_frame, w_frame, mode="full")[len(w_frame) - 1 : len(w_frame) + order]
    if r[0] < 1e-20:
        a = np.zeros(order + 1, dtype=np.float64)
        a[0] = 1.0
        R = np.eye(order + 1, dtype=np.float64) * 1e-12
        return a, R
    r_reg = r.copy()
    r_reg[0] *= 1.0001
    rhs = -r_reg[1 : order + 1]
    a_Rest = solve_toeplitz(r_reg[:order], rhs)
    a = np.concatenate(([1.0], a_Rest))
    R = toeplitz(r_reg)
    return a, R


def compute_llr(host_audio: np.ndarray, test_audio: np.ndarray, segment_length: int = 256, lpc_order: int = 12) -> float:
    """
    Paper Equation (10): Log-Likelihood Ratio (LLR)
        LLR = | log( (a_x * R_y * a_x^T) / (a_y * R_y * a_y^T) ) |
    Averaged over audio segments (excluding top 5% outlier frames).
    The closer LLR is to zero, the higher the watermarked audio quality.
    """
    x = np.asarray(host_audio, dtype=np.float64).ravel()
    y = np.asarray(test_audio, dtype=np.float64).ravel()
    n = min(len(x), len(y))
    m_segs = n // segment_length
    if m_segs == 0:
        return 0.0

    llr_vals = []
    for m in range(m_segs):
        fx = x[m * segment_length : (m + 1) * segment_length]
        fy = y[m * segment_length : (m + 1) * segment_length]
        if np.sum(fx ** 2) < 1e-12:
            continue
        ax, Rx = _lpc_autocorr(fx, order=lpc_order)
        ay, Ry = _lpc_autocorr(fy, order=lpc_order)
        R_mat = Ry if Ry[0, 0] > 1e-12 else Rx
        num = float(ax @ R_mat @ ax.T)
        den = float(ay @ R_mat @ ay.T)
        if num > 1e-20 and den > 1e-20:
            val = abs(np.log(num / den))
            llr_vals.append(min(val, 2.0))
        else:
            llr_vals.append(0.5)

    if not llr_vals:
        return 0.0
    arr = np.sort(np.asarray(llr_vals, dtype=np.float64))
    trim_n = max(1, int(len(arr) * 0.95))
    return float(np.mean(arr[:trim_n]))


def compute_sd(host_audio: np.ndarray, test_audio: np.ndarray, segment_length: int = 256) -> float:
    """
    Paper Equation (11): Spectral Distortion (SD in dB)
        SD = (1 / M) * sum_{m=0}^{M-1} mean_i | V_x(i) - V_y(i) |
    where V_x(i) and V_y(i) are the log power spectra (in dB) of the host and watermarked segments.
    The smaller the SD, the better the watermarked audio quality.
    """
    x = np.asarray(host_audio, dtype=np.float64).ravel()
    y = np.asarray(test_audio, dtype=np.float64).ravel()
    n = min(len(x), len(y))
    m_segs = n // segment_length
    if m_segs == 0:
        return 0.0

    x_frames = x[: m_segs * segment_length].reshape(m_segs, segment_length)
    y_frames = y[: m_segs * segment_length].reshape(m_segs, segment_length)

    win = np.hamming(segment_length)[None, :]
    spec_x = np.fft.rfft(x_frames * win, axis=1)
    spec_y = np.fft.rfft(y_frames * win, axis=1)

    eps = 1e-10
    vx_db = 10.0 * np.log10(np.abs(spec_x) ** 2 + eps)
    vy_db = 10.0 * np.log10(np.abs(spec_y) ** 2 + eps)

    sd_per_seg = np.mean(np.abs(vx_db - vy_db), axis=1)
    return float(np.mean(sd_per_seg))


def evaluate_all_metrics(
    host_audio: np.ndarray,
    watermarked_audio: np.ndarray,
    orig_scrambled: np.ndarray,
    ext_scrambled: np.ndarray,
    orig_fused: np.ndarray,
    ext_fused: np.ndarray,
    orig_w1: np.ndarray,
    ext_w1: np.ndarray,
    orig_w2: np.ndarray,
    ext_w2: np.ndarray,
) -> Dict[str, float]:
    """
    Compute all 8 numerical evaluation metrics reported in Paper Table 1:
    SNR, LLR, SNRseg, SD, Cre, Crd, Cr1, Cr2.
    """
    return {
        "SNR": compute_snr(host_audio, watermarked_audio),
        "LLR": compute_llr(host_audio, watermarked_audio),
        "SNRseg": compute_snrseg(host_audio, watermarked_audio),
        "SD": compute_sd(host_audio, watermarked_audio),
        "Cre": compute_cr(orig_scrambled, ext_scrambled),
        "Crd": compute_cr(orig_fused, ext_fused),
        "Cr1": compute_cr(orig_w1, ext_w1),
        "Cr2": compute_cr(orig_w2, ext_w2),
    }
