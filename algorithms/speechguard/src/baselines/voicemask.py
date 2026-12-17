from __future__ import annotations

import numpy as np

SR = 16000
L_RANGE = (128, 640)


def _seg_reverse(x, L):
    y = x[: (len(x) // L) * L].reshape(-1, L)[:, ::-1].ravel()
    return np.concatenate([y, x[(len(x) // L) * L:]])


def protect(wav, rng=None, L=None):
    rng = np.random.default_rng() if rng is None else rng
    L = int(rng.integers(L_RANGE[0], L_RANGE[1] + 1)) if L is None else int(L)
    x = np.asarray(wav, dtype=np.float64).ravel()
    return _seg_reverse(x, L), (L,)


def recover(masked, params):
    (L,) = params
    return _seg_reverse(np.asarray(masked, dtype=np.float64).ravel(), L)


def attack_guess(rng):
    return (int(rng.integers(L_RANGE[0], L_RANGE[1] + 1)),)


def distortion_to_original(recovered, original):
    n = min(len(recovered), len(original))
    e = float(np.mean((recovered[:n] - original[:n]) ** 2))
    v = float(np.mean(original[:n] ** 2)) + 1e-12
    return e / v
