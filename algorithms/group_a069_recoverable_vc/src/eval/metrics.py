"""
Audio perceptual quality metrics: PESQ, STOI, SNR, Mel-MSE.
"""
from __future__ import annotations

from typing import Dict, Optional

import librosa
import numpy as np
from pystoi import stoi as compute_stoi

try:
    from pesq import pesq as compute_pesq
    HAS_PESQ = True
except Exception:
    HAS_PESQ = False


def align_wavs(ref: np.ndarray, deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(ref), len(deg))
    return ref[:n].astype(np.float32), deg[:n].astype(np.float32)


def evaluate_audio_quality(
    ref_wav: np.ndarray,
    deg_wav: np.ndarray,
    sr: int,
) -> Dict[str, Optional[float]]:
    """Compute PESQ (16kHz wideband), STOI, and SNR between reference and degraded waveform."""
    ref_16k = librosa.resample(ref_wav.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else ref_wav.astype(np.float32)
    deg_16k = librosa.resample(deg_wav.astype(np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else deg_wav.astype(np.float32)
    ref_16k, deg_16k = align_wavs(ref_16k, deg_16k)

    if len(ref_16k) < 4000:
        return {"pesq": None, "stoi": None, "snr_db": None}

    # Normalize scale slightly if needed while preserving relative noise for SNR
    noise = ref_16k - deg_16k
    snr = float(10.0 * np.log10((np.mean(ref_16k ** 2) + 1e-10) / (np.mean(noise ** 2) + 1e-10)))

    try:
        stoi_val = float(compute_stoi(ref_16k, deg_16k, 16000, extended=False))
    except Exception:
        stoi_val = None

    pesq_val: Optional[float] = None
    if HAS_PESQ:
        try:
            pesq_val = float(compute_pesq(16000, ref_16k, deg_16k, "wb"))
        except Exception:
            pesq_val = None

    return {"pesq": pesq_val, "stoi": stoi_val, "snr_db": snr}
