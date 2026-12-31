"""Seven feature families in paper §3.1.5.

The paper lists names, not formulas. These explicit definitions are project
choices and must be recorded in every experiment. No data-fitted normalization.
"""
from dataclasses import dataclass
import numpy as np

FEATURE_DEFINITION_VERSION = "seven_families_v1"

@dataclass(frozen=True)
class FeatureBatch:
    names: tuple[str, ...]
    values: np.ndarray
    last_normalized_spectrum: np.ndarray

def extract_features(frames, sample_rate, subbands, previous_spectrum=None):
    """Rows are frames; subbands is a nonempty named coefficient-matrix mapping.

    Energy=sum(x²); short-time energy=mean(x²); subband peak=max(abs(c)).
    Flux=positive spectral differences squared, after L1 magnitude normalization.
    Centroid/spread use RFFT magnitudes and frequencies in Hz.
    ZCR=count(sign changes)/(frame_length-1), with zero assigned nonnegative.
    On the first chunk, first-frame flux is zero. Pass the last spectrum to
    subsequent chunks so their flux equals processing the sequence together.
    """
    x = np.asarray(frames, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] < 2:
        raise ValueError("Expected nonempty frames with length >= 2")
    if sample_rate <= 0 or not np.isfinite(sample_rate):
        raise ValueError("Invalid sample rate")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite audio frames")
    if not subbands:
        raise ValueError("At least one named subband is required")
    magnitude = np.abs(np.fft.rfft(x, axis=1))
    frequency = np.fft.rfftfreq(x.shape[1], d=1.0/sample_rate)
    total = magnitude.sum(axis=1, keepdims=True)
    normalized = np.divide(magnitude, total, out=np.zeros_like(magnitude), where=total > 0)
    centroid = normalized @ frequency
    spread = np.sqrt(np.maximum(np.sum(normalized*(frequency-centroid[:,None])**2, axis=1), 0))
    previous = np.vstack([normalized[:1], normalized[:-1]])
    if previous_spectrum is not None:
        supplied = np.asarray(previous_spectrum, dtype=np.float64)
        if supplied.shape != (magnitude.shape[1],) or not np.isfinite(supplied).all() or np.any(supplied < 0):
            raise ValueError("Invalid previous spectrum")
        norm_sum = supplied.sum()
        if norm_sum != 0 and not np.isclose(norm_sum, 1, atol=1e-10):
            raise ValueError("Previous spectrum must be L1 normalized or zero")
        previous[0] = supplied
    flux = np.sum(np.maximum(normalized-previous, 0)**2, axis=1)
    energy = np.sum(x*x, axis=1)
    names = ["frame_energy_sum"]
    columns = [energy]
    for name in sorted(subbands):
        band = np.asarray(subbands[name], dtype=np.float64)
        if band.ndim != 2 or band.shape[0] != len(x) or not band.shape[1] or not np.isfinite(band).all():
            raise ValueError(f"Invalid subband {name}")
        names.append("subband_peak_abs:"+name)
        columns.append(np.max(np.abs(band), axis=1))
    names.extend(["spectral_flux_positive_l2","spectral_centroid_hz",
                  "spectral_spread_hz","short_time_energy_mean","zero_crossing_fraction"])
    columns.extend([flux,centroid,spread,energy/x.shape[1],
                    np.mean(np.signbit(x[:,1:]) != np.signbit(x[:,:-1]), axis=1)])
    return FeatureBatch(tuple(names), np.column_stack(columns), normalized[-1].copy())

