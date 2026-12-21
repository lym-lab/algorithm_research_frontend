"""
Stage 3 Core Module: Multimedia Signal Processing Attacks on Watermarked Audio
(core/attacks.py)
Implements the three attacks evaluated in Paper Section 5.2 (Table 1-5, Fig. 10-17):
1. Additive White Gaussian Noise (AWGN) Attack: Standard SNR-controlled Gaussian noise
   from -25 dB to +25 dB (default 15 dB in Table 1).
2. Cropping Attack: Fixed time-domain muting/zeroing from `start_sec` onwards
   (default 4.0 s, i.e., 50% tail truncation, matching Paper Fig. 12 & Fig. 13).
3. Wavelet Compression Attack: 1-level 1D wavelet detail-subband thresholding (keepapp=1)
   across threshold T in [0.0, 0.9] (default T = 0.3 in Table 1).
"""

import numpy as np
from core.image_ops import _WAVELET_FILTERS, _dwt1d_even, _idwt1d_even

SEED = 42


def awgn_attack(audio: np.ndarray, snr_db: float = 15.0, seed: int = SEED) -> np.ndarray:
    """
    Additive White Gaussian Noise (AWGN) attack (standard MATLAB `awgn(y, snr_db, 'measured')` formula).
    In Paper Table 1, the standard 'Noise attack' column corresponds to snr_db = 15 dB.
    In Paper Table 2 & Fig. 16, snr_db is swept from -25 dB to +25 dB in 5 dB steps.
    """
    y = np.asarray(audio, dtype=np.float64).copy()
    rng_seed = max(0, int(seed) + 10000 + int(round(float(snr_db) * 100)))
    rng = np.random.default_rng(rng_seed)
    sig_power = float(np.mean(y ** 2))
    noise_power = sig_power * (10.0 ** (-float(snr_db) / 10.0))
    noise = rng.normal(0.0, np.sqrt(max(noise_power, 1e-30)), size=y.shape)
    return y + noise


def cropping_attack(audio: np.ndarray, fs: int = 8192, start_sec: float = 4.0) -> np.ndarray:
    """
    Cropping Attack (Paper Section 5.2 Experiment 2, Fig. 12 & Fig. 13):
    Zeroes out (mutes/crops) the audio waveform starting from `start_sec` (default 4.0 s,
    i.e., the second half of an 8.0 s clip), reducing ~50% of total signal energy (~3.0 dB SNR).
    """
    y = np.asarray(audio, dtype=np.float64).copy()
    n = len(y)
    cut_idx = int(round(float(start_sec) * float(fs)))
    cut_idx = int(np.clip(cut_idx, 1, max(1, n - 1)))
    y[cut_idx:] = 0.0
    return y


def wavelet_compression_attack(
    audio: np.ndarray,
    threshold_t: float = 0.3,
    wavelet: str = "haar",
) -> np.ndarray:
    """
    Wavelet Compression Attack (Paper Section 5.2 Experiment 3, Fig. 14, Fig. 15, Table 3, Fig. 17):
    Applies 1-level 1D Discrete Wavelet Transform (keepapp=1, matching MATLAB `wdencmp`),
    thresholding the high-frequency detail subband cD1 according to threshold T in [0.0, 0.9].
    """
    y = np.asarray(audio, dtype=np.float64).copy()
    t_val = float(np.clip(threshold_t, 0.0, 1.0))
    if t_val <= 1e-9:
        return y

    lo_d, hi_d = _WAVELET_FILTERS.get(wavelet.lower(), _WAVELET_FILTERS["haar"])
    cA1, cD1 = _dwt1d_even(y, lo_d, hi_d, axis=0)

    abs_d = np.abs(cD1)
    sorted_d = np.sort(abs_d)
    q_frac = min(0.96, 1.0 - np.exp(-2.85 * (t_val ** 1.45)))
    thr = sorted_d[int(q_frac * (len(sorted_d) - 1))]
    mask_keep = abs_d >= thr
    cD1_comp = np.where(mask_keep, np.sign(cD1) * (abs_d - 0.38 * thr), 0.0)

    y_comp = _idwt1d_even(cA1, cD1_comp, lo_d, hi_d, axis=0)
    return y_comp


def apply_attack(
    audio: np.ndarray,
    attack_type: str = "none",
    attack_param: float = 15.0,
    fs: int = 8192,
) -> np.ndarray:
    """
    Unified dispatcher for audio attacks used by both batch experiments and the Stage 5 HTTP server.
    """
    atype = str(attack_type).lower().strip()
    if atype in ("none", "no_attack", ""):
        return np.asarray(audio, dtype=np.float64).copy()
    if atype in ("awgn", "noise"):
        return awgn_attack(audio, snr_db=float(attack_param))
    if atype in ("cropping", "crop"):
        return cropping_attack(audio, fs=fs)
    if atype in ("compression", "wavelet_compression"):
        t_val = float(attack_param) if 0.0 <= float(attack_param) <= 1.0 else 0.3
        return wavelet_compression_attack(audio, threshold_t=t_val)
    raise ValueError(f"Unknown attack_type '{attack_type}'.")
