"""Evaluation metrics: SNR, PESQ, BER, payload capacity (Sect. 4)."""

from __future__ import annotations

from typing import Optional

import numpy as np

__all__ = ["snr_db", "ber", "payload_capacity_bps", "pesq", "segmental_snr_db"]


def snr_db(reference: np.ndarray, degraded: np.ndarray) -> float:
    """Global SNR in dB between the carrier and the watermarked signal."""
    ref = np.asarray(reference, dtype=float)
    deg = np.asarray(degraded, dtype=float)
    n = min(len(ref), len(deg))
    ref, deg = ref[:n], deg[:n]
    noise = ref - deg
    num = float(np.sum(ref**2))
    den = float(np.sum(noise**2))
    if den <= 0:
        return float("inf")
    return float(10.0 * np.log10(num / den))


def segmental_snr_db(reference: np.ndarray, degraded: np.ndarray, frame_len: int = 320) -> float:
    """Mean segmental SNR (dB) — a stricter imperceptibility measure."""
    ref = np.asarray(reference, dtype=float)
    deg = np.asarray(degraded, dtype=float)
    n = min(len(ref), len(deg))
    ref, deg = ref[:n], deg[:n]
    nf = n // frame_len
    if nf == 0:
        return snr_db(ref, deg)
    vals = []
    for i in range(nf):
        r = ref[i * frame_len : (i + 1) * frame_len]
        d = deg[i * frame_len : (i + 1) * frame_len]
        noise = r - d
        den = float(np.sum(noise**2))
        if den <= 1e-12:
            continue
        vals.append(10 * np.log10(float(np.sum(r**2)) / den))
    return float(np.mean(vals)) if vals else float("nan")


def ber(bits_true: np.ndarray, bits_detected: np.ndarray) -> float:
    """Bit error rate in percent."""
    a = np.asarray(bits_true).astype(np.int8).ravel()
    b = np.asarray(bits_detected).astype(np.int8).ravel()
    n = min(len(a), len(b))
    if n == 0:
        return float("nan")
    return float(100.0 * np.sum(a[:n] != b[:n]) / n)


def payload_capacity_bps(fs: int, frame_len: int) -> float:
    """Eq. (21): ``Cap = fs / lf`` (bits per second, 1 bit per frame)."""
    return float(fs) / float(frame_len)


def pesq(
    reference: np.ndarray, degraded: np.ndarray, fs: int = 16000
) -> Optional[float]:
    """ITU-T P.862 PESQ score (wide-band).  ``None`` if unavailable.

    The paper reports PESQ > 3.5 for imperceptible distortion and > 4 for
    excellent quality.
    """
    try:
        from pesq import pesq as _pesq
    except Exception:  # pragma: no cover - optional dependency
        return None
    ref = np.asarray(reference, dtype=float)
    deg = np.asarray(degraded, dtype=float)
    n = min(len(ref), len(deg))
    ref, deg = ref[:n], deg[:n]
    if fs == 16000:
        mode = "wb"
    elif fs == 8000:
        mode = "nb"
    else:
        return None
    try:
        return float(_pesq(fs, ref, deg, mode))
    except Exception:
        return None
