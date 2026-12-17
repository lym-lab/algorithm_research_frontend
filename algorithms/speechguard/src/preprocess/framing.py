from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
FRAME_MS = 36
FRAME_LEN = int(SAMPLE_RATE * FRAME_MS / 1000)


def frame_count(n_samples: int, frame_len: int = FRAME_LEN, hop: int | None = None) -> int:
    hop = frame_len if hop is None else hop
    if n_samples <= 0:
        return 0
    if n_samples <= frame_len:
        return 1
    return 1 + int(np.ceil((n_samples - frame_len) / hop))


def make_frames(wav, frame_len: int = FRAME_LEN, hop: int | None = None):
    hop = frame_len if hop is None else hop
    wav = np.asarray(wav, dtype=np.float64).ravel()
    n = wav.size
    n_frames = frame_count(n, frame_len, hop)
    pad = (n_frames - 1) * hop + frame_len - n if n_frames else 0
    if pad > 0:
        wav = np.pad(wav, (0, pad))
    frames = np.lib.stride_tricks.sliding_window_view(wav, frame_len)[::hop].copy()
    return frames, int(pad)


def frame_span(frame_idx: int, hop: int | None = None, frame_len: int = FRAME_LEN,
               sr: int = SAMPLE_RATE) -> tuple[float, float]:
    hop = frame_len if hop is None else hop
    start = frame_idx * hop / sr
    return start, start + frame_len / sr


def frames_for_span(t_start: float, t_end: float, hop: int | None = None,
                    frame_len: int = FRAME_LEN, sr: int = SAMPLE_RATE) -> tuple[int, int]:
    hop = frame_len if hop is None else hop
    fs = int(np.floor(t_start * sr / hop))
    fe = int(np.ceil(t_end * sr / hop))
    return max(fs, 0), fe
