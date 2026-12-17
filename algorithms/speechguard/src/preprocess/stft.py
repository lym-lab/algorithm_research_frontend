from __future__ import annotations

import numpy as np

from .framing import FRAME_LEN, make_frames

DEFAULT_HOP = FRAME_LEN // 2
CENTER_PAD = FRAME_LEN // 2


def sqrt_hann(n: int) -> np.ndarray:
    i = np.arange(n)
    return np.sqrt(0.5 - 0.5 * np.cos(2.0 * np.pi * i / n))


def frames_centered(wav, frame_len: int = FRAME_LEN, hop: int | None = None):
    hop = DEFAULT_HOP if hop is None else hop
    x = np.asarray(wav, dtype=np.float64).ravel()
    x = np.concatenate([np.zeros(CENTER_PAD), x])
    return make_frames(x, frame_len, hop)


def stft(wav, frame_len: int = FRAME_LEN, hop: int | None = None, window: np.ndarray | None = None):
    hop = DEFAULT_HOP if hop is None else hop
    w = sqrt_hann(frame_len) if window is None else np.asarray(window, dtype=np.float64)
    frames, pad = frames_centered(wav, frame_len, hop)
    spec = np.fft.rfft(frames * w, n=frame_len, axis=-1)
    return spec, pad


def istft(spec, frame_len: int = FRAME_LEN, hop: int | None = None,
          window: np.ndarray | None = None, target_len: int | None = None) -> np.ndarray:
    hop = DEFAULT_HOP if hop is None else hop
    w = sqrt_hann(frame_len) if window is None else np.asarray(window, dtype=np.float64)
    frames = np.fft.irfft(spec, n=frame_len, axis=-1) * w
    n_frames = spec.shape[0]
    out_len = (n_frames - 1) * hop + frame_len
    y = np.zeros(out_len)
    wss = np.zeros(out_len)
    for i in range(n_frames):
        s = i * hop
        y[s:s + frame_len] += frames[i]
        wss[s:s + frame_len] += w * w
    mask = wss > 1e-12
    y[mask] /= wss[mask]
    y[~mask] = 0.0
    y = y[CENTER_PAD:]
    if target_len is not None:
        y = y[:target_len]
    return y
