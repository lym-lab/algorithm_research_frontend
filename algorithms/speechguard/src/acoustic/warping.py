from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.preprocess.framing import FRAME_LEN, make_frames
from src.preprocess.vad import merge_short_segments, segmentation, voiced_flags

PI = np.pi
FINE_FACTOR = 16
FINE_N = FRAME_LEN * FINE_FACTOR
DIST_RANGE = (0.5, 0.6)
N_RANGE = (1, 10)
MIN_SEG_FRAMES = 3
SLOPE_MAX = 2.0


@dataclass
class SegmentParams:

    frame_start: int
    frame_end: int
    alpha: np.ndarray
    beta: np.ndarray
    dist: float

    @property
    def n(self) -> int:
        return len(self.alpha)


def piecewise_warp(omega, alpha: float) -> np.ndarray:
    omega = np.asarray(omega, dtype=np.float64)
    w0 = 7 * PI / 8 if alpha <= 1 else 7 * PI / (8 * alpha)
    up = alpha * omega
    down = alpha * w0 + (PI - alpha * w0) / (PI - w0) * (omega - w0)
    return np.where(omega <= w0, up, down)


def multi_warp(omega, alpha, beta) -> np.ndarray:
    alpha = np.concatenate([[0.0], np.asarray(alpha, dtype=np.float64), [PI]])
    beta = np.concatenate([[0.0], np.asarray(beta, dtype=np.float64), [PI]])
    omega = np.asarray(omega, dtype=np.float64)
    seg = np.clip(np.searchsorted(alpha, omega, side="right") - 1, 0, alpha.size - 2)
    slope = (beta[seg + 1] - beta[seg]) / (alpha[seg + 1] - alpha[seg])
    return slope * (omega - alpha[seg]) + beta[seg]


def inverse_multi_warp(omega, alpha, beta) -> np.ndarray:
    return multi_warp(omega, beta, alpha)


def distortion_strength(alpha=None, beta=None, warp=None, n_grid: int = 20001,
                        grid: np.ndarray | None = None) -> float:
    grid = np.linspace(0.0, PI, n_grid) if grid is None else np.asarray(grid, dtype=np.float64)
    f = warp(grid) if warp is not None else multi_warp(grid, alpha, beta)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(np.abs(f - grid), grid))


def gen_params(n: int | None = None, dist_range=DIST_RANGE,
               rng: np.random.Generator | None = None, max_trials: int = 20000):
    rng = np.random.default_rng() if rng is None else rng
    if n is None:
        n = int(rng.integers(N_RANGE[0], N_RANGE[1] + 1))
    lo, hi = dist_range
    k = n + 1
    slo_lo, slo_hi = 1.0 / SLOPE_MAX, SLOPE_MAX
    for _ in range(max_trials):
        gaps = rng.dirichlet(np.ones(k)) * PI
        u = rng.uniform(slo_lo - 1.0, slo_hi - 1.0, k)
        u -= float((gaps * u).sum() / PI)
        for _ in range(20):
            np.clip(u, slo_lo - 1.0, slo_hi - 1.0, out=u)
            r = float((gaps * u).sum() / PI)
            if abs(r) < 1e-12:
                break
            idx = int(np.argmax(u)) if r > 0 else int(np.argmin(u))
            take = max(min(r, slo_hi - 1.0 - u[idx]), min(r, slo_lo - 1.0 - u[idx]))
            u[idx] -= take
        slopes = 1.0 + u
        alpha = np.cumsum(gaps)[:-1]
        beta = np.cumsum(slopes * gaps)[:-1]
        if np.any(alpha <= 0) or np.any(alpha >= PI) or np.any(beta <= 0) or np.any(beta >= PI):
            continue
        d = distortion_strength(alpha, beta)
        if lo <= d <= hi:
            return alpha, beta, d
    raise RuntimeError(f"gen_params: {max_trials} 次内未抽到满足 dist∈{dist_range} 且"
                       f"斜率∈[{slo_lo:.2g},{slo_hi:.2g}] 的参数（n={n}）")


def _frame_view(wav):
    frames, _pad = make_frames(wav)
    spec = np.fft.rfft(frames, axis=-1)
    omega = np.linspace(0.0, PI, spec.shape[1])
    return frames, spec, omega


def _warp_frames(frames: np.ndarray, omega: np.ndarray, freq_map) -> np.ndarray:
    fine = np.fft.rfft(frames, n=FINE_N, axis=-1)
    omega_fine = np.linspace(0.0, PI, FINE_N // 2 + 1)
    target = np.asarray(freq_map(omega), dtype=np.float64)
    out = np.empty((frames.shape[0], omega.size), dtype=np.complex128)
    for i in range(frames.shape[0]):
        out[i].real = np.interp(target, omega_fine, fine[i].real)
        out[i].imag = np.interp(target, omega_fine, fine[i].imag)
    return out


def _apply(wav, archive=None, n=None, dist_range=DIST_RANGE, rng=None, invert=False,
           param_pool=None):
    wav = np.asarray(wav, dtype=np.float64).ravel()
    rng = np.random.default_rng() if rng is None else rng
    frames, spec, omega = _frame_view(wav)
    new_spec = spec.copy()

    if not invert:
        flags = voiced_flags(spec)
        segs = merge_short_segments(segmentation(flags), MIN_SEG_FRAMES)
        archive = []
        for fs, fe, _voiced in segs:
            if param_pool:
                alpha, beta, d = param_pool[rng.integers(len(param_pool))]
            else:
                alpha, beta, d = gen_params(n, dist_range, rng)
            new_spec[fs:fe + 1] = _warp_frames(
                frames[fs:fe + 1], omega,
                lambda w, a=alpha, b=beta: multi_warp(w, a, b),
            )
            archive.append(SegmentParams(fs, fe, alpha, beta, d))
        out_frames = np.fft.irfft(new_spec, n=FRAME_LEN, axis=-1)
        return out_frames.ravel()[: wav.size], archive

    for seg in archive:
        new_spec[seg.frame_start:seg.frame_end + 1] = _warp_frames(
            frames[seg.frame_start:seg.frame_end + 1], omega,
            lambda w, a=seg.alpha, b=seg.beta: inverse_multi_warp(w, a, b),
        )
    out_frames = np.fft.irfft(new_spec, n=FRAME_LEN, axis=-1)
    return out_frames.ravel()[: wav.size]


def _apply_ola(wav, archive=None, n=None, dist_range=DIST_RANGE, rng=None, invert=False,
               param_pool=None):
    from src.preprocess.stft import DEFAULT_HOP, frames_centered, istft, sqrt_hann

    wav = np.asarray(wav, dtype=np.float64).ravel()
    rng = np.random.default_rng() if rng is None else rng
    frames, _pad = frames_centered(wav)
    w = sqrt_hann(FRAME_LEN)
    spec = np.fft.rfft(frames * w, axis=-1)
    omega = np.linspace(0.0, PI, spec.shape[1])
    omega_fine = np.linspace(0.0, PI, FINE_N // 2 + 1)
    new_spec = spec.copy()

    def warp_frames(i0, i1, alpha, beta, inverse):
        fmap = inverse_multi_warp if inverse else multi_warp
        for i in range(i0, i1):
            fine = np.fft.rfft(frames[i] * w, n=FINE_N)
            tgt = fmap(omega, alpha, beta)
            new_spec[i] = (np.interp(tgt, omega_fine, fine.real)
                           + 1j * np.interp(tgt, omega_fine, fine.imag))

    if not invert:
        flags = voiced_flags(np.fft.rfft(make_frames(wav)[0], axis=-1))
        segs = merge_short_segments(segmentation(flags), MIN_SEG_FRAMES)
        archive = []
        for fs, fe, _voiced in segs:
            if param_pool:
                alpha, beta, d = param_pool[rng.integers(len(param_pool))]
            else:
                alpha, beta, d = gen_params(n, dist_range, rng)
            warp_frames(fs * 2, min((fe + 1) * 2, spec.shape[0]), alpha, beta, False)
            archive.append(SegmentParams(fs, fe, alpha, beta, d))
        return istft(new_spec, target_len=wav.size), archive

    for seg in archive:
        warp_frames(seg.frame_start * 2, min((seg.frame_end + 1) * 2, spec.shape[0]),
                    seg.alpha, seg.beta, True)
    return istft(new_spec, target_len=wav.size)


def _apply_single(wav, archive=None, n=None, dist_range=DIST_RANGE, rng=None,
                  invert=False, param_pool=None):
    from src.preprocess.stft import frames_centered, istft, sqrt_hann

    wav = np.asarray(wav, dtype=np.float64).ravel()
    rng = np.random.default_rng() if rng is None else rng
    frames, _pad = frames_centered(wav)
    win = frames * sqrt_hann(FRAME_LEN)
    fine = np.fft.rfft(win, n=FINE_N, axis=-1)
    omega_fine = np.linspace(0.0, PI, FINE_N // 2 + 1)
    omega = np.linspace(0.0, PI, FRAME_LEN // 2 + 1)

    if not invert:
        alpha, beta, d = (param_pool[rng.integers(len(param_pool))] if param_pool
                          else gen_params(n, dist_range, rng))
        archive = [SegmentParams(0, frames.shape[0] - 1, alpha, beta, d)]
        tgt = multi_warp(omega, alpha, beta)
    else:
        seg = archive[0]
        tgt = inverse_multi_warp(omega, seg.alpha, seg.beta)

    idx = np.clip(np.searchsorted(omega_fine, tgt, side="right") - 1,
                  0, len(omega_fine) - 2)
    denom = omega_fine[idx + 1] - omega_fine[idx]
    w1 = (tgt - omega_fine[idx]) / denom
    S = np.zeros((len(tgt), len(omega_fine)))
    S[np.arange(len(tgt)), idx] = 1.0 - w1
    S[np.arange(len(tgt)), idx + 1] = w1
    new_spec = fine @ S.T
    return istft(new_spec, target_len=wav.size), archive


def protect(wav, n: int | None = None, dist_range=DIST_RANGE, rng=None,
            param_pool: list | None = None, mode: str = "single"):
    fn = {"block": _apply, "ola": _apply_ola, "single": _apply_single}[mode]
    return fn(wav, n=n, dist_range=dist_range, rng=rng, invert=False,
              param_pool=param_pool)


def recover(wav_protected, archive: list[SegmentParams], mode: str = "single"):
    fn = {"block": _apply, "ola": _apply_ola, "single": _apply_single}[mode]
    if mode == "single":
        out, _ = fn(wav_protected, archive=archive, invert=True)
        return out
    return fn(wav_protected, archive=archive, invert=True)
