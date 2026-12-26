"""Single-stream version of the v2 speech calibration in the research benchmark."""

from math import sqrt

import numpy as np
from scipy.signal import butter, sosfilt

from . import watermark as wm

CALIBRATION = ("clean", "awgn_20db", "hpf_50hz", "requantize_8bit", "jitter", "echo_50ms")


def _pcm(x, bits):
    limit = 1 << (bits - 1)
    return np.clip(np.rint(x * limit), -limit, limit - 1).astype(np.int16)


def _jitter(x, seed):
    rng = np.random.default_rng(seed)
    blocks = len(x) // 100
    indices = np.arange(blocks) * 100 + rng.integers(0, 100, size=blocks)
    counts = np.ones(len(x), dtype=np.int8)
    counts[indices] = 2 * rng.integers(0, 2, size=blocks)
    return np.repeat(x, counts)


def optimize(plan, payload, seed):
    # As in the archived benchmark, the single input has stream index zero.
    search_seed, fit_seed, _ = map(int, np.random.SeedSequence([seed, 0]).generate_state(3))
    jitter_seed = int(np.random.SeedSequence([fit_seed, 3]).generate_state(1)[0])
    x = plan.samples
    noise = np.random.default_rng(fit_seed).standard_normal(len(x), dtype=np.float32)
    noise_power = wm.power(noise)
    highpass = butter(2, 50, "highpass", fs=plan.rate, output="sos")

    def echo(y):
        delay = round(plan.rate * 0.05)
        out = y.copy()
        out[delay:] += 0.05 * y[:-delay]
        return out

    def channel(transform):
        def score(alpha, key, selection, threshold):
            marked = x.copy()
            marked[plan.indices] += alpha * plan.delta
            return wm.extract(transform(marked), key, selection, threshold)
        return score

    channels = (
        wm.AffineCalibration(plan, 1, x.copy()),
        channel(lambda y: y + (sqrt(wm.power(y) / noise_power) * 0.1) * noise),
        channel(lambda y: sosfilt(highpass, y)),
        channel(lambda y: _pcm(_pcm(y, 16) / 32768, 8) / 128),
        channel(lambda y: _jitter(y, jitter_seed)),
        channel(echo),
    )
    return wm.tune(plan, payload, channels, search_seed, population=10, generations=20,
                   selection="stored", threshold="block")
