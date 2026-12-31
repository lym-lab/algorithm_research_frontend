from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..bits import majority_decode, repeated_schedule
from .common import WatermarkMetadata, frame_slice, validate_audio_payload


@dataclass(frozen=True)
class SSAWWatermarker:
    frame_length: int = 2048
    hop_length: int = 2048
    repetitions: int = 7
    strength: float = 0.04
    seed: int = 3802

    def _code(self, frame_index: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed + frame_index * 104729)
        code = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), self.frame_length)
        code -= code.mean()
        return code / (np.linalg.norm(code) + 1e-12)

    def embed(self, audio: np.ndarray, bits: np.ndarray, sample_rate: int = 16000) -> tuple[np.ndarray, WatermarkMetadata]:
        output, payload, required = validate_audio_payload(
            audio, bits, self.frame_length, self.hop_length, self.repetitions
        )
        schedule = repeated_schedule(payload, self.repetitions)
        for index in range(required):
            region = frame_slice(index, self.hop_length, self.frame_length)
            frame = output[region]
            rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2) + 1e-12))
            sign = 1.0 if schedule[index] else -1.0
            output[region] = frame + sign * self.strength * rms * np.sqrt(self.frame_length) * self._code(index)
        metadata = WatermarkMetadata(
            method="ssaw",
            version="ssaw-v1",
            sample_rate=sample_rate,
            original_samples=len(audio),
            frame_length=self.frame_length,
            hop_length=self.hop_length,
            payload_bits=len(payload),
            repetitions=self.repetitions,
            parameters={"strength": self.strength, "seed": self.seed},
        )
        return np.clip(output, -1.0, 1.0), metadata

    def extract(self, audio: np.ndarray, metadata: WatermarkMetadata | dict) -> np.ndarray:
        meta = metadata.to_dict() if isinstance(metadata, WatermarkMetadata) else metadata
        configured = SSAWWatermarker(frame_length=meta["frame_length"], hop_length=meta["hop_length"],
                                    repetitions=meta["repetitions"], strength=meta["parameters"]["strength"],
                                    seed=meta["parameters"]["seed"])
        values = np.asarray(audio, dtype=np.float32).reshape(-1)
        count = meta["payload_bits"] * meta["repetitions"]
        observations = []
        for index in range(count):
            region = frame_slice(index, meta["hop_length"], meta["frame_length"])
            if region.stop > len(values):
                observations.append(0.5)
                continue
            score = float(np.dot(values[region] - values[region].mean(), configured._code(index)))
            observations.append(score >= 0.0)
        return majority_decode(np.asarray(observations), meta["payload_bits"], meta["repetitions"])

