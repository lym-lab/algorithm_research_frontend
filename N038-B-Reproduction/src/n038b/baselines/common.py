from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np


@dataclass(frozen=True)
class WatermarkMetadata:
    method: str
    version: str
    sample_rate: int
    original_samples: int
    frame_length: int
    hop_length: int
    payload_bits: int
    repetitions: int
    parameters: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_audio_payload(audio: np.ndarray, bits: np.ndarray, frame_length: int, hop_length: int, repetitions: int) -> tuple[np.ndarray, np.ndarray, int]:
    signal = np.asarray(audio, dtype=np.float32).reshape(-1)
    payload = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if signal.size < frame_length:
        raise ValueError("audio is shorter than one frame")
    if np.any((payload != 0) & (payload != 1)):
        raise ValueError("payload must contain only 0 and 1")
    frames = 1 + (signal.size - frame_length) // hop_length
    required = payload.size * repetitions
    if frames < required:
        raise ValueError(f"audio supplies {frames} frames but {required} are required")
    return signal.copy(), payload, required


def frame_slice(index: int, hop_length: int, frame_length: int) -> slice:
    start = index * hop_length
    return slice(start, start + frame_length)


def sine_window(length: int) -> np.ndarray:
    # Nonzero endpoints make non-overlap reconstruction less discontinuous than Hann.
    n = np.arange(length, dtype=np.float64)
    return np.sin(np.pi * (n + 0.5) / length).astype(np.float32)

