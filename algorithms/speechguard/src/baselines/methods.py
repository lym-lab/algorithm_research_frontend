from __future__ import annotations

import numpy as np

from src.acoustic.warping import (FINE_N, FRAME_LEN, SegmentParams, _warp_frames,
                                  piecewise_warp, multi_warp, PI)
from src.preprocess.framing import make_frames
from src.preprocess.vad import merge_short_segments, segmentation, voiced_flags
from src.preprocess.stft import frames_centered, istft, sqrt_hann

MIN_SEG_FRAMES = 3


def _table_pair(fwd: np.ndarray, grid: np.ndarray) -> tuple:
    def f(w):
        return np.interp(w, grid, fwd)

    def finv(w):
        return np.interp(w, fwd, grid)
    return f, finv


def map_single(alpha: float):
    grid = np.linspace(0.0, PI, 4001)
    return _table_pair(piecewise_warp(grid, alpha), grid)


def map_mcadams(A: float, c: float, P: float):
    assert A * 2 * PI / P < 1.0, "McAdams 参数不满足单调可逆条件"
    grid = np.linspace(0.0, PI, 4001)
    fwd = grid + A * np.sin(2 * PI * (grid - c) / P)
    fwd[0], fwd[-1] = 0.0, PI
    return _table_pair(fwd, grid)


def map_overo(alpha: np.ndarray, beta: np.ndarray):
    grid = np.linspace(0.0, PI, 4001)
    return _table_pair(multi_warp(grid, alpha, beta), grid)


def _clip_open(vals, rng, margin=0.05):
    v = np.asarray(vals, np.float64)
    return np.clip(v, margin * PI, (1 - margin) * PI)


def gen_params_single(rng):
    return float(rng.uniform(0.6, 1.7))


def gen_params_mcadams(rng):
    A = rng.uniform(0.05, 0.25) * PI
    P = rng.uniform(0.6, 1.2) * PI
    c = rng.uniform(0.15, 0.85) * PI
    while A * 2 * PI / P >= 0.98:
        A *= 0.9
    return (float(A), float(c), float(P))


def gen_params_overo(rng):
    a = rng.uniform(0.1, 0.9) * PI
    b = rng.uniform(0.1, 0.9) * PI
    return (np.array([a]), np.array([b]))


def _apply_maps(wav, seg_maps, invert):
    wav = np.asarray(wav, dtype=np.float64).ravel()
    frames, _ = frames_centered(wav)
    win = frames * sqrt_hann(FRAME_LEN)
    fine = np.fft.rfft(win, n=FINE_N, axis=-1)
    omega_fine = np.linspace(0.0, PI, FINE_N // 2 + 1)
    omega = np.linspace(0.0, PI, FRAME_LEN // 2 + 1)
    new_spec = np.empty((frames.shape[0], omega.size), dtype=np.complex128)
    for (i0, i1, f, finv) in seg_maps:
        tgt = (finv if invert else f)(omega)
        idx = np.clip(np.searchsorted(omega_fine, tgt, side="right") - 1,
                      0, len(omega_fine) - 2)
        denom = omega_fine[idx + 1] - omega_fine[idx]
        w1 = (tgt - omega_fine[idx]) / denom
        S = np.zeros((len(tgt), len(omega_fine)))
        S[np.arange(len(tgt)), idx] = 1.0 - w1
        S[np.arange(len(tgt)), idx + 1] = w1
        new_spec[i0:i1] = fine[i0:i1] @ S.T
    return istft(new_spec, target_len=wav.size)


def _segments(wav):
    n_frames = int(np.ceil(len(np.asarray(wav).ravel()) / FRAME_LEN))
    return [(0, n_frames)]


METHODS = {
    "single":  ("single2",  gen_params_single),
    "mcadams": ("mcadams",  gen_params_mcadams),
    "overo":   ("overo",    gen_params_overo),
}


def _build_map(method, p):
    if method == "single":
        return map_single(p)
    if method == "mcadams":
        return map_mcadams(*p)
    if method == "overo":
        return map_overo(*p)
    raise KeyError(method)


def protect(wav, method: str, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    _, gen = METHODS[method]
    wav = np.asarray(wav, dtype=np.float64).ravel()
    params = gen(rng)
    f, finv = _build_map(method, params)
    segs = [(0, frames_centered(wav)[0].shape[0], f, finv)]
    return _apply_maps(wav, segs, invert=False), [params]


def recover(wav_protected, archive, method: str):
    wav_protected = np.asarray(wav_protected, dtype=np.float64).ravel()
    (params,) = archive
    f, finv = _build_map(method, params)
    segs = [(0, frames_centered(wav_protected)[0].shape[0], f, finv)]
    return _apply_maps(wav_protected, segs, invert=True)


def gen_attack_params(method, rng):
    _, gen = METHODS[method]
    return gen(rng)
