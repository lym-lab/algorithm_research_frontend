"""Shared PCM conversion and E20 checkpoint loader."""
import hashlib
from pathlib import Path
import numpy as np


def waveform(samples):
    x = np.asarray(samples)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('Expected finite mono 16 kHz samples')
    if x.dtype == np.int16:
        return x.astype(np.float64) / 32768
    if not np.issubdtype(x.dtype,np.floating) or np.any(np.abs(x)>1):
        raise ValueError('Expected PCM16 or normalized floating-point samples')
    return x.astype(np.float64)


def load_weights(path, expected_sha256):
    path=Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected_sha256:
        raise ValueError('Frozen checkpoint hash mismatch')
    with np.load(path,allow_pickle=False) as checkpoint:
        return [checkpoint[f'arr_{i}'] for i in range(9)]
