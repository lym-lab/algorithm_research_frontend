from __future__ import annotations

import numpy as np
from scipy.ndimage import zoom
from scipy.signal import stft


def coefficient_block(
    audio: np.ndarray,
    sample_rate: int = 16000,
    output_shape: tuple[int, int] = (128, 128),
    nperseg: int = 512,
    hop_length: int = 256,
) -> np.ndarray:
    """Create the B-side 1x128x128 model adapter from independently read audio.

    This adapter is intentionally versioned separately from A's PC-DWT/CSVD
    block. Formal main-method comparisons must swap in A's frozen adapter.
    """
    values = np.asarray(audio, dtype=np.float32).reshape(-1)
    if len(values) < nperseg:
        values = np.pad(values, (0, nperseg - len(values)))
    _, _, spectrum = stft(
        values,
        fs=sample_rate,
        window="flattop",
        nperseg=nperseg,
        noverlap=nperseg - hop_length,
        boundary=None,
        padded=False,
    )
    matrix = np.log1p(np.abs(spectrum)).astype(np.float32)
    scale = (output_shape[0] / matrix.shape[0], output_shape[1] / max(matrix.shape[1], 1))
    resized = zoom(matrix, scale, order=1)
    resized = resized[: output_shape[0], : output_shape[1]]
    if resized.shape != output_shape:
        resized = np.pad(resized, ((0, output_shape[0] - resized.shape[0]), (0, output_shape[1] - resized.shape[1])))
    mean, std = float(resized.mean()), float(resized.std())
    return ((resized - mean) / max(std, 1e-6))[None, ...].astype(np.float32)


def make_segment_blocks(
    audio: np.ndarray,
    segment_samples: int = 32768,
    hop_samples: int = 32768,
    sample_rate: int = 16000,
) -> np.ndarray:
    values = np.asarray(audio, dtype=np.float32).reshape(-1)
    blocks = []
    for start in range(0, max(len(values) - segment_samples + 1, 0), hop_samples):
        blocks.append(coefficient_block(values[start : start + segment_samples], sample_rate))
    if not blocks:
        blocks.append(coefficient_block(values, sample_rate))
    return np.stack(blocks)

