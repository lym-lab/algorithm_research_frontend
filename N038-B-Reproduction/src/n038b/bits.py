from __future__ import annotations

import numpy as np


def random_bits(length: int, seed: int) -> np.ndarray:
    if length <= 0:
        raise ValueError("length must be positive")
    return np.random.default_rng(seed).integers(0, 2, length, dtype=np.uint8)


def bytes_to_bits(data: bytes, bitorder: str = "big") -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder=bitorder)


def bits_to_bytes(bits: np.ndarray, bitorder: str = "big") -> bytes:
    values = np.asarray(bits, dtype=np.uint8).reshape(-1)
    padding = (-len(values)) % 8
    if padding:
        values = np.pad(values, (0, padding))
    return np.packbits(values, bitorder=bitorder).tobytes()


def repeated_schedule(bits: np.ndarray, repetitions: int) -> np.ndarray:
    values = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    return np.repeat(values, repetitions)


def majority_decode(observations: np.ndarray, bit_count: int, repetitions: int) -> np.ndarray:
    values = np.asarray(observations, dtype=np.float64).reshape(-1)
    required = bit_count * repetitions
    if len(values) < required:
        raise ValueError(f"need {required} observations, received {len(values)}")
    grouped = values[:required].reshape(bit_count, repetitions)
    return (grouped.mean(axis=1) >= 0.5).astype(np.uint8)

