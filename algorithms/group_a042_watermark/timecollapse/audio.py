"""Mono audio I/O with explicit sample-rate conversion."""

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16000


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if not audio.shape[0] or not np.isfinite(audio).all():
        raise ValueError(f"empty or non-finite audio: {path}")
    audio = audio.mean(axis=1)
    if sr != sample_rate:
        divisor = gcd(sr, sample_rate)
        audio = resample_poly(audio, sample_rate // divisor, sr // divisor)
    return np.ascontiguousarray(audio, dtype=np.float32)


def fit_length(audio: np.ndarray, length: int, rng=None) -> np.ndarray:
    if length < 1:
        raise ValueError("length must be positive")
    if len(audio) > length:
        start = int(rng.integers(len(audio) - length + 1)) if rng is not None else 0
        audio = audio[start:start + length]
    return np.pad(audio, (0, max(0, length - len(audio)))).astype(np.float32)


def save_audio(path: str | Path, audio: np.ndarray):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(audio, dtype=np.float32), SAMPLE_RATE, subtype="FLOAT")
