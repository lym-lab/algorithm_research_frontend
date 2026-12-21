"""用播放源波形对齐实体翻录。全程只用音频内容估计时延和采样时钟。"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.ndimage import map_coordinates, median_filter
from scipy.signal import butter, fftconvolve, sosfiltfilt


@dataclass(frozen=True)
class Alignment:
    # 录音采样点 = offset + ratio * 播放源采样点（两边已换算到同一采样率）。
    offset: float
    ratio: float
    method: str
    anchors: int
    span_s: float
    median_correlation: float
    residual_ms: float
    polarity: int = 1
    local_offsets: tuple[tuple[float, float], ...] = ()


def _band(x: np.ndarray, sr: int, low: float, high: float) -> np.ndarray:
    sos = butter(3, (low, high), fs=sr, btype="bandpass", output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def _features(x: np.ndarray, sr: int, step: int) -> np.ndarray:
    length = len(x) // step * step
    bands = ((220, 850), (850, 2000), (2000, min(4600, sr * 0.45)))
    return np.array([
        np.log(np.sqrt((_band(x, sr, lo, hi)[:length].reshape(-1, step) ** 2).mean(axis=1)) + 1e-4)
        for lo, hi in bands
    ])


def _ncc(needle: np.ndarray, haystack: np.ndarray) -> np.ndarray:
    """每个完整滑窗单独去均值、归一化，避免静音或电平变化扭曲峰值。"""
    needle = needle.astype(np.float64) - float(needle.mean())
    n = len(needle)
    haystack = haystack.astype(np.float64)
    sums = np.r_[0.0, np.cumsum(haystack)]
    squares = np.r_[0.0, np.cumsum(haystack ** 2)]
    power = squares[n:] - squares[:-n] - (sums[n:] - sums[:-n]) ** 2 / n
    denom = np.sqrt(np.maximum(power, 0) * np.dot(needle, needle))
    corr = fftconvolve(haystack, needle[::-1], mode="valid")
    return np.divide(corr, denom, out=np.zeros_like(corr), where=denom > 1e-10)


def _fit(matches: list[tuple[float, float, float]], sr: int, tolerance: float,
         max_drift: float, method: str) -> Alignment | None:
    """在有限 anchor 集合枚举直线，用一致性筛掉错峰，再拟合时钟。"""
    if len(matches) < 3:
        return None
    src, rec, corr = np.asarray(matches).T
    min_span = (src[-1] - src[0]) * 0.5
    best_score = (0, -np.inf)
    best_mask = None
    for i, j in combinations(range(len(src)), 2):
        span = src[j] - src[i]
        if span < min_span:
            continue
        ratio = (rec[j] - rec[i]) / span
        if abs(ratio - 1) > max_drift:
            continue
        error = np.abs(rec - (rec[i] + ratio * (src - src[i])))
        mask = error <= tolerance
        score = (int(mask.sum()), -float(np.median(error[mask])))
        if score > best_score:
            best_score, best_mask = score, mask
    if best_mask is None or best_score[0] < max(3, (len(src) + 1) // 2):
        return None

    ratio, offset = np.polyfit(src[best_mask], rec[best_mask], 1)
    if abs(ratio - 1) > max_drift:
        return None
    error = rec[best_mask] - (offset + ratio * src[best_mask])
    return Alignment(float(offset), float(ratio), method, best_score[0],
                     float(np.ptp(src[best_mask]) / sr),
                     float(np.median(np.abs(corr[best_mask]))),
                     float(np.sqrt(np.mean(error ** 2)) * 1000 / sr),
                     -1 if np.median(corr[best_mask]) < 0 else 1)


def _wave_matches(ref: np.ndarray, rec: np.ndarray, coarse: Alignment,
                  starts: np.ndarray, width: int, margin: int,
                  min_correlation: float) -> list[tuple[float, float, float]]:
    matches = []
    for st in starts:
        approx = round(coarse.offset + coarse.ratio * st)
        lo, hi = max(0, approx - margin), min(len(rec) - width, approx + margin)
        if hi <= lo:
            continue
        scores = _ncc(ref[st:st + width], rec[lo:hi + width])
        pos = int(np.abs(scores).argmax())
        peak = scores[pos]
        if abs(peak) < min_correlation:
            continue
        fraction = 0.0
        if 0 < pos < len(scores) - 1:
            left, center, right = np.abs(scores[pos - 1:pos + 2])
            curvature = left - 2 * center + right
            if curvature < -1e-10:
                fraction = 0.5 * (left - right) / curvature
        matches.append((st + width / 2, lo + pos + fraction + width / 2, peak))
    return matches


def _fit_local(ref: np.ndarray, rec: np.ndarray, coarse: Alignment,
               sr: int, width: int) -> Alignment | None:
    """只有密集锚点相干且时延变化连续时，才启用时变校正。"""
    starts = np.arange(0, len(ref) - width + 1, round(0.25 * sr))
    matches = _wave_matches(ref, rec, coarse, starts, width, round(0.04 * sr), 0.35)
    if len(matches) < max(8, 0.75 * len(starts)):
        return None
    src, pos, corr = np.asarray(matches).T
    span = float(np.ptp(src))
    median_corr = float(np.median(np.abs(corr)))
    if span < 0.85 * len(ref) or np.max(np.diff(src)) > 1.25 * sr or median_corr < 0.65:
        return None
    lags = pos - src
    offsets = median_filter(lags, size=3, mode="nearest")
    slopes = np.diff(offsets) / np.diff(src)
    if np.min(slopes) <= -1 or np.quantile(np.abs(slopes), 0.95) > 0.04:
        return None
    ratio, offset = np.polyfit(src, src + offsets, 1)
    residual = float(np.sqrt(np.mean((lags - offsets) ** 2)) * 1000 / sr)
    return Alignment(float(offset), float(ratio), "local_waveform", len(src), span / sr,
                     median_corr, residual, -1 if np.median(corr) < 0 else 1,
                     tuple(zip(src.tolist(), offsets.tolist())))


def align_recording(ref: np.ndarray, rec: np.ndarray, sr: int,
                    max_drift_ppm: float = 5000) -> Alignment:
    """频带包络定位头部，局部带通波形估计样点偏移与线性漂移。"""
    if sr < 8000 or min(len(ref), len(rec)) < 3 * sr:
        raise ValueError("对齐至少需要 3 秒音频和 8 kHz 采样率")
    if not (np.isfinite(ref).all() and np.isfinite(rec).all()):
        raise ValueError("音频含 NaN 或 Inf")
    if min(float(np.std(ref)), float(np.std(rec))) < 1e-5:
        raise ValueError("播放源或录音接近静音")

    max_drift = max_drift_ppm / 1e6
    step = sr // 500
    er, ec = _features(ref, sr, step), _features(rec, sr, step)
    width = min(4 * sr // step, er.shape[1] // 3, ec.shape[1] // 2)
    coarse_matches = []
    for st in np.linspace(0, er.shape[1] - width, 9, dtype=int):
        scores = np.mean([_ncc(a[st:st + width], b) for a, b in zip(er, ec)], axis=0)
        pos = int(scores.argmax())
        if scores[pos] >= 0.28:
            coarse_matches.append((st * step, pos * step, scores[pos]))
    coarse = _fit(coarse_matches, sr, 0.035 * sr, max_drift + 0.002, "envelope")
    if coarse is None or coarse.span_s < 0.40 * len(ref) / sr:
        raise ValueError("包络无法确认是同一段播放内容，检查播放文件、录音长度及输入设备")

    a = _band(ref, sr, 550, min(4600, sr * 0.45))
    b = _band(rec, sr, 550, min(4600, sr * 0.45))
    width = int(0.12 * sr)
    starts = np.linspace(0, len(a) - width, 33, dtype=int)
    matches = _wave_matches(a, b, coarse, starts, width, round(0.055 * sr), 0.13)
    fine = _fit(matches, sr, 0.00020 * sr, max_drift, "waveform")
    if fine is not None and (fine.anchors < 5 or fine.span_s < 0.45 * len(ref) / sr):
        fine = None
    if fine is not None and fine.residual_ms <= 0.06 and fine.anchors >= 0.7 * len(starts):
        return fine
    local = _fit_local(a, b, coarse, sr, width) or _fit_local(a, b, coarse, sr, width // 2)
    return local or fine or coarse


def warp_recording(rec: np.ndarray, length: int, offset: float, ratio: float,
                   local_offsets: tuple[tuple[float, float], ...] = ()) -> tuple[np.ndarray, float]:
    """恢复源文件的段起点和长度。覆盖率只统计录音里实际存在的样点。"""
    grid = np.arange(length, dtype=np.float64)
    if local_offsets:
        anchors, offsets = np.asarray(local_offsets).T
        indices = grid + np.interp(grid, anchors, offsets)
    else:
        indices = offset + ratio * grid
    covered = float(np.mean((indices >= 0) & (indices <= len(rec) - 1)))
    audio = map_coordinates(rec, [indices], order=3, mode="constant", cval=0.0)
    return audio, covered
