from __future__ import annotations

import numpy as np

AT = 0.7
A1 = 0.25
DELTA = 1.99


def voiced_flags(spec, at: float = AT, a1: float = A1, delta: float = DELTA) -> np.ndarray:
    spec = np.asarray(spec)
    peaks = np.abs(spec).max(axis=1)
    phi = np.empty_like(peaks)
    prev = peaks[0] + delta
    for k, mk in enumerate(peaks):
        phi[k] = at * (mk + delta) + a1 * prev
        prev = phi[k]
    return peaks >= phi


def segmentation(flags: np.ndarray) -> list[tuple[int, int, bool]]:
    flags = np.asarray(flags, dtype=bool)
    n = flags.size
    segs: list[tuple[int, int, bool]] = []
    start = 0
    for i in range(1, n + 1):
        if i == n or flags[i] != flags[start]:
            segs.append((start, i - 1, bool(flags[start])))
            start = i
    return segs


def merge_short_segments(segs: list[tuple[int, int, bool]],
                         min_len: int = 1) -> list[tuple[int, int, bool]]:
    if min_len <= 1 or not segs:
        return list(segs)
    out = [list(segs[0])]
    for seg in segs[1:]:
        fs, fe, voiced = seg
        if fe - fs + 1 < min_len:
            if len(out) > 0:
                out[-1][1] = fe
                out[-1][2] = out[-1][2] or voiced
            else:
                out.append([fs, fe, voiced])
        else:
            if out and out[-1][1] + 1 == fs and out[-1][2] == voiced:
                out[-1][1] = fe
            else:
                out.append([fs, fe, voiced])
    if len(out) > 1 and out[0][1] - out[0][0] + 1 < min_len:
        out[1][0] = out[0][0]
        out[1][2] = out[1][2] or out[0][2]
        out.pop(0)
    return [tuple(s) for s in out]
