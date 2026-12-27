"""Built-in demo carrier for the one-click demo.

The repository does not ship the THCHS-30 audio (see ``.gitignore``), so the
one-click demo needs a carrier that is always available.  This module

* prefers a real THCHS-30 utterance when the dataset is present, and
* otherwise synthesises a speech-like signal — harmonic source, three formant
  resonances, syllable-rate amplitude modulation and a little noise.

The synthetic carrier follows the idea of the earlier simplified version of
this project; it is re-implemented here so that the demo works from a fresh
clone without any external data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

__all__ = ["synthesize_speech_like", "load_demo_carrier"]

DEFAULT_FORMANTS = ((730.0, 90.0), (1090.0, 70.0), (2440.0, 60.0))


def synthesize_speech_like(fs: int = 16000, duration: float = 3.0,
                           seed: int = 42) -> np.ndarray:
    """Speech-like test signal in ``[-1, 1]``."""
    rng = np.random.default_rng(seed)
    n = int(fs * duration)
    t = np.arange(n) / fs
    f0 = 120.0
    signal = np.zeros(n)
    for k in range(1, 9):
        freq = f0 * k
        amp = 1.0 / k
        for f, bw in DEFAULT_FORMANTS:
            amp *= np.exp(-((freq - f) ** 2) / (2 * bw ** 2))
        signal += amp * np.sin(2 * np.pi * freq * t + rng.uniform(0, np.pi))
    signal *= 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t) ** 2   # syllable-rate envelope
    signal += 0.02 * rng.standard_normal(n)
    signal /= np.max(np.abs(signal)) + 1e-12
    return signal.astype(np.float64)


def load_demo_carrier(root: Path, fs: int = 16000,
                      max_seconds: float = 10.0) -> Tuple[np.ndarray, str]:
    """Return ``(carrier, source_description)``.

    A real utterance from ``data/thchs30/wav`` is used when available (cut to
    ``max_seconds`` so the demo stays fast); otherwise the synthetic carrier is
    returned.
    """
    wav_dir = Path(root) / "data" / "thchs30" / "wav"
    files = sorted(wav_dir.glob("*.wav")) if wav_dir.exists() else []
    if files:
        try:
            import soundfile as sf

            x, sr = sf.read(str(files[0]), dtype="float32", always_2d=False)
            x = np.asarray(x, dtype=float)
            if x.ndim > 1:
                x = x.mean(axis=1)
            if sr != fs:
                from math import gcd

                from scipy.signal import resample_poly

                g = gcd(fs, int(sr))
                x = resample_poly(x, fs // g, int(sr) // g)
            x = x[: int(max_seconds * fs)]
            peak = float(np.max(np.abs(x))) or 1.0
            if peak > 1.0:
                x = x / peak
            return x, f"THCHS-30 真实语音 {files[0].name}（前 {len(x) / fs:.1f} s）"
        except Exception:
            pass
    return synthesize_speech_like(fs), "内置合成类语音信号（3 s）"
