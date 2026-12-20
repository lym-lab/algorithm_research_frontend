"""1D tight-frame Framelet transform utilities.

This module provides a practical 1D implementation of a symmetric tight
framelet with two wavelet generators (three analysis/synthesis filters total),
suited for the paper's lowpass-coefficient embedding pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class FrameletLevelDetail:
    """Two high-frequency subbands produced at one decomposition level."""

    highpass_1: FloatArray
    highpass_2: FloatArray


def get_selesnick_abdelnour_filters() -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return the published Framelet2X ``filters1`` analysis coefficients.

    Source: Selesnick, *A Symmetric Framelet ToolBox*, filters1 listing,
    https://eeweb.engineering.nyu.edu/iselesni/Framelet2X/ToolBoxDoc.pdf.
    """
    h0 = np.array([
        0.00069616789827, -0.02692519074183, -0.04145457368920,
        0.19056483888763, 0.58422553883167, 0.58422553883167,
        0.19056483888763, -0.04145457368920, -0.02692519074183,
        0.00069616789827,
    ], dtype=np.float64)
    h1 = np.array([
        -0.00014203017443, 0.00549320005590, 0.01098019299363,
        -0.13644909765612, -0.21696226276259, 0.33707999754362,
        0.33707999754362, -0.21696226276259, -0.13644909765612,
        0.01098019299363, 0.00549320005590, -0.00014203017443,
    ], dtype=np.float64)
    h2 = np.array([
        0.00014203017443, -0.00549320005590, -0.00927404236573,
        0.07046152309968, 0.13542356651691, -0.64578354990472,
        0.64578354990472, -0.13542356651691, -0.07046152309968,
        0.00927404236573, 0.00549320005590, -0.00014203017443,
    ], dtype=np.float64)
    return h0, h1, h2


def _check_signal_1d(signal: FloatArray) -> FloatArray:
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("signal must be a non-empty 1D array.")
    if not np.all(np.isfinite(x)):
        raise ValueError("signal must contain only finite values.")
    return x


def _validate_filters(
    filters: tuple[FloatArray, FloatArray, FloatArray],
) -> tuple[FloatArray, FloatArray, FloatArray]:
    h0, h1, h2 = (np.asarray(filt, dtype=np.float64) for filt in filters)
    for filt in (h0, h1, h2):
        if filt.ndim != 1 or filt.size == 0 or filt.size % 2 or not np.all(np.isfinite(filt)):
            raise ValueError("Each filter must be a non-empty, finite, even-length 1D array.")
    if h1.size != h2.size:
        raise ValueError("The bandpass and highpass filters must have the same length.")
    return h0, h1, h2


def _reflected_indices(indices: NDArray[np.intp], length: int) -> NDArray[np.intp]:
    """Half-sample symmetric extension, including each boundary sample."""
    folded = indices % (2 * length)
    return np.where(folded < length, folded, 2 * length - 1 - folded)


def _channel_indices(length: int, filt: FloatArray, channel: int) -> NDArray[np.intp]:
    half = filt.size // 2
    counts = (length // 2, length // 2 + 1, length // 2 - 1)
    starts = (half, half - 1, half + 1)
    positions = starts[channel] + 2 * np.arange(counts[channel], dtype=np.intp)
    return _reflected_indices(positions[:, None] - np.arange(filt.size, dtype=np.intp), length)


def _analysis_stage(signal: FloatArray, filters: tuple[FloatArray, FloatArray, FloatArray]) -> tuple[FloatArray, FloatArray, FloatArray]:
    outputs = [np.sum(signal[_channel_indices(signal.size, filt, i)] * filt, axis=1)
               for i, filt in enumerate(filters)]
    outputs[1][[0, -1]] /= np.sqrt(2.0)
    return outputs[0], outputs[1], outputs[2]


def _synthesis_stage(
    bands: tuple[FloatArray, FloatArray, FloatArray],
    filters: tuple[FloatArray, FloatArray, FloatArray],
) -> FloatArray:
    length = 2 * bands[0].size
    output = np.zeros(length, dtype=np.float64)
    for channel, (band, filt) in enumerate(zip(bands, filters)):
        weights = band.copy()
        if channel == 1:
            weights[[0, -1]] /= np.sqrt(2.0)
        indices = _channel_indices(length, filt, channel)
        np.add.at(output, indices.ravel(), (weights[:, None] * filt).ravel())
    return output


def framelet_decompose(
    signal: FloatArray,
    level: int,
    *,
    filters: tuple[FloatArray, FloatArray, FloatArray] | None = None,
) -> tuple[FloatArray, list[FrameletLevelDetail]]:
    """Multi-level 1D framelet decomposition.

    Parameters
    ----------
    signal:
        Real-valued 1D signal.
    level:
        Decomposition depth. ``len(signal)`` must be divisible by ``2**level``.
    filters:
        Optional custom even-length (h0, h1, h2) analysis filters. The two
        detail filters must have equal length. Tightness is not checked.

    Returns
    -------
    lowpass:
        Final approximation coefficients at level ``level``.
    details:
        A list of highpass pairs for each level from fine to coarse:
        ``details[0]`` is level 1, ``details[-1]`` is level ``level``.

    Notes
    -----
    Uses the Framelet2X half-sample symmetric boundary and bandpass endpoint
    normalization. For zero-based index i, extension maps i modulo 2N to i
    when i < N and otherwise to 2N-1-i. This is MATLAB's endpoint-repeating
    extension [x(A:-1:1), x, x(N:-1:N-A+1)]. The smallest stage must
    accommodate half of each filter.
    """
    x = _check_signal_1d(signal)
    if not isinstance(level, int) or isinstance(level, bool) or level < 1:
        raise ValueError("level must be a positive integer.")
    if x.size % (2**level) != 0:
        raise ValueError("signal length must be divisible by 2**level.")

    bank = _validate_filters(get_selesnick_abdelnour_filters() if filters is None else filters)
    if x.size // (2 ** (level - 1)) < max(filt.size // 2 for filt in bank):
        raise ValueError("The final analysis stage is shorter than half the filter length.")

    current = x
    details: list[FrameletLevelDetail] = []
    for _ in range(level):
        low, high_1, high_2 = _analysis_stage(current, bank)
        details.append(FrameletLevelDetail(highpass_1=high_1, highpass_2=high_2))
        current = low
    return current, details


def framelet_reconstruct(
    lowpass: FloatArray,
    details: list[FrameletLevelDetail],
    *,
    filters: tuple[FloatArray, FloatArray, FloatArray] | None = None,
) -> FloatArray:
    """Inverse transform for :func:`framelet_decompose`."""
    if not details:
        raise ValueError("details must be a non-empty list of framelet levels.")
    current = _check_signal_1d(lowpass)

    bank = _validate_filters(get_selesnick_abdelnour_filters() if filters is None else filters)

    for detail in reversed(details):
        high_1 = _check_signal_1d(detail.highpass_1)
        high_2 = _check_signal_1d(detail.highpass_2)
        if high_1.size != current.size + 1 or high_2.size != current.size - 1:
            raise ValueError("Expected bandpass and highpass lengths of lowpass length +1 and -1.")
        if 2 * current.size < max(filt.size // 2 for filt in bank):
            raise ValueError("A synthesis stage is shorter than half the filter length.")
        current = _synthesis_stage((current, high_1, high_2), bank)

    return current


def framelet_parseval_ratio(signal: FloatArray, lowpass: FloatArray, details: list[FrameletLevelDetail]) -> float:
    """Return coefficient-energy to signal-energy ratio.

    For Parseval tight-frame behavior, the ratio should be close to 1.
    """
    x = _check_signal_1d(signal)
    energy_signal = float(np.linalg.norm(x) ** 2)
    if energy_signal == 0.0:
        raise ValueError("signal energy is zero; parseval ratio is undefined.")

    low = _check_signal_1d(lowpass)
    total = float(np.linalg.norm(low) ** 2)
    for detail in details:
        total += float(np.linalg.norm(_check_signal_1d(detail.highpass_1)) ** 2)
        total += float(np.linalg.norm(_check_signal_1d(detail.highpass_2)) ** 2)
    return total / energy_signal


def framelet_reconstruction_relative_error(signal: FloatArray, reconstructed: FloatArray) -> float:
    """Return ||x - x_hat||_2 / ||x||_2."""
    x = _check_signal_1d(signal)
    xr = _check_signal_1d(reconstructed)
    if x.shape != xr.shape:
        raise ValueError("signal and reconstructed must have the same shape.")
    denom = float(np.linalg.norm(x))
    if denom == 0.0:
        raise ValueError("signal norm is zero; relative error is undefined.")
    return float(np.linalg.norm(x - xr) / denom)
