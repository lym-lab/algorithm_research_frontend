from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..bits import majority_decode, repeated_schedule
from .common import WatermarkMetadata, frame_slice, validate_audio_payload


def _wrap_phase(value: float) -> float:
    return float((value + np.pi) % (2 * np.pi) - np.pi)


@dataclass(frozen=True)
class PhaseCodingWatermarker:
    frame_length: int = 2048
    hop_length: int = 2048
    repetitions: int = 5
    bin_a: int = 80
    bin_b: int = 96
    phase_offset: float = np.pi / 2

    def embed(self, audio: np.ndarray, bits: np.ndarray, sample_rate: int = 16000) -> tuple[np.ndarray, WatermarkMetadata]:
        output, payload, required = validate_audio_payload(
            audio, bits, self.frame_length, self.hop_length, self.repetitions
        )
        if not 1 <= self.bin_a < self.bin_b < self.frame_length // 2:
            raise ValueError("phase bins must be distinct positive non-Nyquist bins")
        schedule = repeated_schedule(payload, self.repetitions)
        for index in range(required):
            region = frame_slice(index, self.hop_length, self.frame_length)
            spectrum = np.fft.rfft(output[region].astype(np.float64))
            phase_a, phase_b = np.angle(spectrum[self.bin_a]), np.angle(spectrum[self.bin_b])
            common = np.angle(np.exp(1j * phase_a) + np.exp(1j * phase_b))
            target = self.phase_offset if schedule[index] else -self.phase_offset
            spectrum[self.bin_a] = abs(spectrum[self.bin_a]) * np.exp(1j * (common + target / 2))
            spectrum[self.bin_b] = abs(spectrum[self.bin_b]) * np.exp(1j * (common - target / 2))
            output[region] = np.fft.irfft(spectrum, n=self.frame_length).astype(np.float32)
        metadata = WatermarkMetadata(
            method="phase",
            version="phase-v1",
            sample_rate=sample_rate,
            original_samples=len(audio),
            frame_length=self.frame_length,
            hop_length=self.hop_length,
            payload_bits=len(payload),
            repetitions=self.repetitions,
            parameters={"bin_a": self.bin_a, "bin_b": self.bin_b, "phase_offset": self.phase_offset},
        )
        return np.clip(output, -1.0, 1.0), metadata

    def extract(self, audio: np.ndarray, metadata: WatermarkMetadata | dict) -> np.ndarray:
        meta = metadata.to_dict() if isinstance(metadata, WatermarkMetadata) else metadata
        values = np.asarray(audio, dtype=np.float32).reshape(-1)
        count = meta["payload_bits"] * meta["repetitions"]
        a = meta["parameters"]["bin_a"]
        b = meta["parameters"]["bin_b"]
        observations = []
        for index in range(count):
            region = frame_slice(index, meta["hop_length"], meta["frame_length"])
            if region.stop > len(values):
                observations.append(0.5)
                continue
            spectrum = np.fft.rfft(values[region].astype(np.float64))
            difference = _wrap_phase(np.angle(spectrum[a]) - np.angle(spectrum[b]))
            observations.append(np.sin(difference) >= 0.0)
        return majority_decode(np.asarray(observations), meta["payload_bits"], meta["repetitions"])

