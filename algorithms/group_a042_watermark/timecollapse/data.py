import numpy as np


def slot_ids(windows: int, messages: int, slot_seconds=2):
    return ((np.arange(windows) // slot_seconds) % messages).astype(np.int64)


def make_features(scores: np.ndarray, messages=1, slot_seconds=2, slot_flags=True):
    scores = np.asarray(scores, dtype=np.float32)
    if scores.ndim != 2 or scores.shape[1] != 32 or not np.isfinite(scores).all():
        raise ValueError("expected finite [time,32] raw WavMark scores")
    probabilities = 1 / (1 + np.exp(-np.clip(scores, -30, 30)))
    stats = np.stack([np.abs(scores).mean(axis=1), (probabilities * (1 - probabilities)).mean(axis=1)], axis=1)
    values = [scores, stats]
    if messages == 2 and slot_flags:
        # Aligned 1-second chunks never cross the configured 2-second slot boundary.
        values.append(np.eye(3, dtype=np.float32)[slot_ids(len(scores), messages, slot_seconds)])
    return np.concatenate(values, axis=1).astype(np.float32)
