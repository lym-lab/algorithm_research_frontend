from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import correlate, correlation_lags, stft
from scipy.stats import t, ttest_rel
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)


def mse(reference: np.ndarray, estimate: np.ndarray) -> float:
    ref, est = _paired(reference, estimate)
    return float(np.mean((ref.astype(np.float64) - est.astype(np.float64)) ** 2))


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    ref, est = _paired(reference, estimate)
    signal = float(np.sum(ref.astype(np.float64) ** 2))
    noise = float(np.sum((ref.astype(np.float64) - est.astype(np.float64)) ** 2))
    if noise == 0:
        return math.inf
    return -math.inf if signal == 0 else 10.0 * math.log10(signal / noise)


def psnr_db(reference: np.ndarray, estimate: np.ndarray, peak: float = 1.0) -> float:
    error = mse(reference, estimate)
    return math.inf if error == 0 else 10.0 * math.log10((peak * peak) / error)


def bit_error_rate(expected: np.ndarray, predicted: np.ndarray) -> float:
    if np.asarray(expected).size != np.asarray(predicted).size:
        raise ValueError("BER requires equal-length vectors; declare missing bits as erasures separately")
    truth, guess = _paired(expected, predicted)
    return float(np.mean(truth != guess))


def normalized_correlation(expected: np.ndarray, predicted: np.ndarray) -> float:
    truth, guess = _paired(expected, predicted)
    a = 2.0 * truth.astype(np.float64) - 1.0
    b = 2.0 * guess.astype(np.float64) - 1.0
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))


def classification_metrics(expected: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    if np.asarray(expected).size != np.asarray(predicted).size:
        raise ValueError("classification requires equal-length labels")
    truth, guess = _paired(expected, predicted)
    matrix = confusion_matrix(truth, guess, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    specificity = tn / max(tn + fp, 1)
    sensitivity = tp / max(tp + fn, 1)
    return {
        "accuracy": float(accuracy_score(truth, guess)),
        "precision": float(precision_score(truth, guess, zero_division=0)),
        "recall": float(recall_score(truth, guess, zero_division=0)),
        "f1": float(f1_score(truth, guess, zero_division=0)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "fpr": float(fp / max(fp + tn, 1)),
        "fnr": float(fn / max(fn + tp, 1)),
        "mcc": float(matthews_corrcoef(truth, guess)),
        "kappa": float(cohen_kappa_score(truth, guess)),
        "ber": bit_error_rate(truth, guess),
        "nc": normalized_correlation(truth, guess),
    }


def align_audio(reference: np.ndarray, estimate: np.ndarray, max_shift: int) -> tuple[np.ndarray, int]:
    ref = np.asarray(reference, dtype=np.float32).reshape(-1)
    est = np.asarray(estimate, dtype=np.float32).reshape(-1)
    window = min(len(ref), len(est), max(4096, 2 * max_shift + 1))
    corr = correlate(est[:window], ref[:window], mode="full", method="fft")
    lags = correlation_lags(window, window, mode="full")
    valid = np.abs(lags) <= max_shift
    lag = int(lags[valid][np.argmax(corr[valid])])
    if lag > 0:
        aligned = est[lag:]
    elif lag < 0:
        aligned = np.pad(est, (-lag, 0))
    else:
        aligned = est
    return aligned, lag


def summarize(values: list[float], confidence: float = 0.95) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("values cannot be empty")
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    half = float(t.ppf((1 + confidence) / 2, array.size - 1)) * std / math.sqrt(array.size) if array.size > 1 else 0.0
    return {"n": int(array.size), "mean": mean, "std": std, "ci_level": confidence, "ci_low": mean - half, "ci_high": mean + half}


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    if np.asarray(a).size != np.asarray(b).size or np.asarray(a).size < 2:
        raise ValueError("paired tests require at least two paired recording/run observations")
    result = ttest_rel(a, b)
    return {"t": float(result.statistic), "p": float(result.pvalue), "n": int(np.asarray(a).size)}


def log_spectral_distance(reference: np.ndarray, estimate: np.ndarray, frame_length=512, hop_length=256) -> float:
    ref, est = _paired(reference, estimate)
    if len(ref) < frame_length:
        ref = np.pad(ref, (0, frame_length - len(ref)))
        est = np.pad(est, (0, frame_length - len(est)))
    parameters = dict(window="hann", nperseg=frame_length, noverlap=frame_length-hop_length,
                      boundary=None, padded=False)
    _, _, ref_stft = stft(ref, **parameters)
    _, _, est_stft = stft(est, **parameters)
    ref_db = 10 * np.log10(np.maximum(np.abs(ref_stft) ** 2, 1e-10))
    est_db = 10 * np.log10(np.maximum(np.abs(est_stft) ** 2, 1e-10))
    return float(np.sqrt(np.mean((ref_db - est_db) ** 2, axis=0)).mean())


def segmented_pesq(reference: np.ndarray, estimate: np.ndarray, sample_rate=16000,
                   segment_seconds=8.0, mode="wb") -> dict:
    """PESQ on speech segments; report valid/failed counts instead of filling failures."""
    from pesq import pesq
    if sample_rate not in (8000, 16000) or (mode == "wb" and sample_rate != 16000):
        raise ValueError("PESQ supports 8/16 kHz; wideband requires 16 kHz")
    ref, est = _paired(reference, estimate)
    length = int(round(sample_rate * segment_seconds))
    if length < int(.25 * sample_rate):
        raise ValueError("PESQ segments must be at least 0.25 seconds")
    values, failures = [], 0
    for start in range(0, len(ref), length):
        left, right = ref[start:start+length], est[start:start+length]
        if len(left) < int(.25 * sample_rate):
            continue
        try:
            values.append(float(pesq(sample_rate, left, right, mode)))
        except Exception as exc:
            # Only PESQ's declared signal-domain errors are skippable.
            from pesq import PesqError
            if not isinstance(exc, PesqError):
                raise
            failures += 1
    return {"mean": float(np.mean(values)) if values else None, "scores": values,
            "valid_segments": len(values), "failed_segments": failures,
            "sample_rate": sample_rate, "mode": mode, "segment_seconds": segment_seconds}


def _paired(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left = np.asarray(a).reshape(-1)
    right = np.asarray(b).reshape(-1)
    count = min(len(left), len(right))
    if count == 0:
        raise ValueError("inputs cannot be empty")
    return left[:count], right[:count]

