"""Equations 16–29 with explicit conventions for unspecified details."""

from dataclasses import dataclass
from functools import lru_cache
from math import ceil, exp, fsum, inf, log10
from random import Random

import numpy as np

from . import bch
from .transforms import SIZE, forward, inverse

ROWS, COLUMNS = np.where(~np.eye(4, dtype=bool).T)
ROWS, COLUMNS = COLUMNS, ROWS  # Visit off-diagonal slots column by column.
BITS_PER_MATRIX = len(ROWS)
MATRICES = ceil(bch.N / BITS_PER_MATRIX)
DIAGONAL = np.arange(4)
SUB_SAMPLES = np.arange(SIZE)


@dataclass(frozen=True)
class DetectionKey:
    rate: int
    kind: str
    offsets: np.ndarray
    # Products U1[row, k] * V1[col, k] suffice for Equation 25.
    weights: np.ndarray


@dataclass(frozen=True)
class EmbeddingPlan:
    samples: np.ndarray
    rate: int
    kind: str
    offsets: np.ndarray
    indices: np.ndarray
    singular: np.ndarray
    message: np.ndarray
    delta: np.ndarray


@dataclass(frozen=True)
class Detection:
    payload: tuple
    corrected: int | None
    raw: tuple
    matched_slots: int
    slots: int


@lru_cache(maxsize=None)
def hamming(size):
    return np.hamming(size)


def frame_energy(frames, window):
    weights = np.square(window).astype(frames.dtype)
    return np.einsum("ij,j,ij->i", frames, weights, frames)


def selected_offsets(frames, energies, kind, size):
    selected = energies > energies.max(initial=0) * (0.02 if kind == "speech" else 0.04)
    if kind == "speech":
        crossings = np.count_nonzero((frames[:, :-1] < 0) != (frames[:, 1:] < 0), axis=1)
        selected &= crossings < 20
    frame_count = ceil(MATRICES / (size // SIZE))
    starts = size * np.flatnonzero(selected)[:frame_count]
    return (starts[:, None] + np.arange(0, size - SIZE + 1, SIZE)).ravel()[:MATRICES]


def frame_offsets(samples, rate, kind):
    if rate not in (8000, 16000, 44100):
        raise ValueError("Sample rate must be 8000, 16000, or 44100 Hz")
    if kind not in ("speech", "music"):
        raise ValueError("Kind must be speech or music")
    size = rate // 100
    samples = np.asarray(samples)
    frames = samples[:len(samples) // size * size].reshape(-1, size)
    window = hamming(size)
    return selected_offsets(frames, frame_energy(frames, window), kind, size), window


def prepare(samples, rate, kind, payload):
    samples = np.asarray(samples)
    offsets, window = frame_offsets(samples, rate, kind)
    if len(offsets) < MATRICES:
        raise ValueError(f"Watermark needs {MATRICES} eligible subframes, found {len(offsets)}")
    codeword = bch.encode(payload)
    bits = np.pad(codeword, (0, MATRICES * BITS_PER_MATRIX - bch.N))
    message = np.zeros((MATRICES, 4, 4))
    message[:, ROWS, COLUMNS] = bits.reshape(MATRICES, BITS_PER_MATRIX)
    indices = offsets[:, None] + SUB_SAMPLES
    taper = window[indices % len(window)]
    left, singular, right = np.linalg.svd(forward(samples[indices] * taper))
    # U (S + alpha W) V^T = A + alpha U W V^T.
    delta = inverse(left @ message @ right) / taper
    return EmbeddingPlan(samples, rate, kind, offsets, indices, singular, message, delta)


def key_for(plan, alpha):
    modified = alpha * plan.message
    modified[:, DIAGONAL, DIAGONAL] = plan.singular
    left, _, right = np.linalg.svd(modified)
    weights = left[:, ROWS, :] * right.swapaxes(-1, -2)[:, COLUMNS, :]
    return DetectionKey(plan.rate, plan.kind, plan.offsets, weights)


def embed(plan, alpha):
    if not 0 < alpha <= 0.1:
        raise ValueError("Embedding strength must be in (0, 0.1]")
    output = plan.samples.copy()
    output[plan.indices] += alpha * plan.delta
    return output, key_for(plan, alpha)


def detect(samples, key, offsets, window, threshold):
    offsets = offsets[offsets + SIZE <= len(samples)]
    indices = offsets[:, None] + SUB_SAMPLES
    matrices = forward(np.asarray(samples)[indices] * window[indices % len(window)])
    singular = np.linalg.svd(matrices, compute_uv=False)
    payload, corrected, raw = decode_singular_values(key, singular, threshold)
    return Detection(payload, corrected, raw,
                     int(np.count_nonzero(offsets == key.offsets[:len(offsets)])), len(offsets))


def decode_singular_values(key, singular, threshold):
    scores = np.einsum("ijk,ik->ij", key.weights[:len(singular)], singular)
    if threshold == "block":
        decisions = scores > scores.mean(axis=1, keepdims=True)
    elif threshold == "global":
        decisions = scores > scores.mean() if scores.size else scores
    else:
        raise ValueError("Threshold must be block or global")
    raw = tuple(map(int, decisions.ravel()[:bch.N]))
    raw += (0,) * (bch.N - len(raw))
    payload, corrected = bch.decode(raw)
    return payload, corrected, raw


def extract(samples, key, selection="reselect", threshold="block"):
    if selection == "reselect":
        offsets, window = frame_offsets(samples, key.rate, key.kind)
    elif selection == "stored":
        offsets, window = key.offsets, hamming(key.rate // 100)
    else:
        raise ValueError("Selection must be reselect or stored")
    return detect(samples, key, offsets, window, threshold)


def ber(expected, detected):
    return sum(a != b for a, b in zip(expected, detected, strict=True)) / len(expected)


def correlation(expected, detected):
    norm = (sum(a*a for a in expected) * sum(b*b for b in detected))**0.5
    return sum(a*b for a, b in zip(expected, detected, strict=True)) / norm if norm else 0.0


def power(samples):
    return float(np.einsum("i,i->", samples, samples, dtype=np.float64))


def snr(reference, output):
    if len(reference) != len(output):
        return None
    return energy_snr(power(reference), power(np.subtract(reference, output)))


def energy_snr(signal, error):
    if error == 0:
        return inf
    return 10 * log10(signal / error) if signal > 0 else -inf


def firefly(objective, seed, population=10, generations=20, gamma=1.0, beta0=1.0):
    if population < 1 or generations < 1 or gamma < 0 or beta0 < 0:
        raise ValueError("Invalid Firefly settings")
    random = Random(seed)
    lower, upper = 0.0001, 0.1
    positions = [random.uniform(lower, upper) for _ in range(population)]
    best = (inf, inf)
    history = []
    cache = {}
    for generation in range(generations):
        fitness = []
        for alpha in positions:
            if alpha not in cache:
                cache[alpha] = objective(alpha)
            fitness.append(cache[alpha])
            best = min(best, (cache[alpha], alpha))
        history.append({"generation": generation + 1, "alpha": best[1], "fitness": best[0]})
        updated = []
        for i, alpha in enumerate(positions):
            for j, other in enumerate(positions):
                if fitness[j] < fitness[i]:
                    attraction = beta0 * exp(-gamma * (alpha - other)**2)
                    alpha += attraction * (other - alpha) + 0.01 * random.gauss(0, 1)
                    alpha = min(upper, max(lower, alpha))
            updated.append(alpha)
        positions = updated
    return best[1], history


class AffineCalibration:
    """Reuse unaffected frame energies for a deterministic sample-wise channel."""

    def __init__(self, plan, scale, background):
        self.plan = plan
        self.background = background
        self.delta = scale * plan.delta
        self.size = plan.rate // 100
        self.window = hamming(self.size)
        self.frames = background[:len(background) // self.size * self.size].reshape(-1, self.size)
        self.energies = frame_energy(self.frames, self.window)
        self.changed = np.unique(plan.offsets // self.size)
        self.original = background[plan.indices].copy()

    def __call__(self, alpha, key, selection, threshold):
        self.background[self.plan.indices] = self.original + alpha * self.delta
        try:
            if selection == "stored":
                offsets = key.offsets
            else:
                energies = self.energies.copy()
                energies[self.changed] = frame_energy(self.frames[self.changed], self.window)
                offsets = selected_offsets(self.frames, energies, key.kind, self.size)
            return detect(self.background, key, offsets, self.window, threshold)
        finally:
            self.background[self.plan.indices] = self.original


def tune(plan, payload, calibration, seed, population=10, generations=20,
         selection="reselect", threshold="block"):
    cover_energy = power(plan.samples)
    delta_energy = power(plan.delta.ravel())

    def objective(alpha):
        quality = energy_snr(cover_energy, alpha**2 * delta_energy)
        if quality <= 0:
            return inf
        key = key_for(plan, alpha)
        errors = [ber(payload, attack(alpha, key, selection, threshold).payload)
                  for attack in calibration]
        return 0.6 * (fsum(errors) / len(errors)) + 0.4 / quality

    if not calibration:
        raise ValueError("Firefly needs at least one calibration channel")
    alpha, history = firefly(objective, seed, population, generations)
    if history[-1]["fitness"] == inf:
        raise ValueError("Every Firefly candidate had non-positive embedding SNR")
    return alpha, history
