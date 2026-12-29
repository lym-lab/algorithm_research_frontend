"""VoicePrivacy-compatible metric primitives without external dependencies."""

from __future__ import annotations

import numpy as np


def equal_error_rate(scores: np.ndarray, same_speaker: np.ndarray) -> float:
    """Return EER in percent from similarity scores and binary trial labels."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(same_speaker, dtype=bool)
    if labels.all() or (~labels).all():
        raise ValueError("EER needs both target and non-target trials")
    thresholds = np.r_[np.inf, np.sort(np.unique(scores))[::-1], -np.inf]
    fars, frrs = [], []
    for threshold in thresholds:
        accept = scores >= threshold
        fars.append(accept[~labels].mean())
        frrs.append((~accept[labels]).mean())
    fars, frrs = np.asarray(fars), np.asarray(frrs)
    i = np.argmin(np.abs(fars - frrs))
    return float(50.0 * (fars[i] + frrs[i]))


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word-level Levenshtein error rate in percent."""
    ref, hyp = reference.strip().split(), hypothesis.strip().split()
    previous = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        current = [i]
        for j, b in enumerate(hyp, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return 100.0 * previous[-1] / max(len(ref), 1)


def unweighted_average_recall(labels: np.ndarray, predictions: np.ndarray) -> float:
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    recalls = [(predictions[labels == c] == c).mean() for c in np.unique(labels)]
    return float(100.0 * np.mean(recalls))


def pearson_f0_correlation(source_f0: np.ndarray, anonymous_f0: np.ndarray) -> float:
    source_f0, anonymous_f0 = np.asarray(source_f0), np.asarray(anonymous_f0)
    n = min(len(source_f0), len(anonymous_f0))
    mask = (source_f0[:n] > 0) & (anonymous_f0[:n] > 0)
    if mask.sum() < 2:
        return float("nan")
    return float(100.0 * np.corrcoef(source_f0[:n][mask], anonymous_f0[:n][mask])[0, 1])
