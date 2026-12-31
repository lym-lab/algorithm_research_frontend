from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..bits import majority_decode, repeated_schedule
from .common import WatermarkMetadata, frame_slice, validate_audio_payload


@dataclass(frozen=True)
class QIMWatermarker:
    frame_length: int = 1024
    hop_length: int = 1024
    repetitions: int = 5
    bin_index: int = 96
    delta_ratio: float = 0.08
    # PCM rounding error can be coherent at the carrier frequency. The floor
    # exceeds twice N times the PCM step for the default 1024-sample frame.
    delta_floor: float = 0.075

    def _delta(self, magnitude: np.ndarray) -> float:
        # A local median can be unstable when quantization moves its few tiny
        # neighboring bins. Aggregate unmodified bins to stabilize blind steps.
        unmodified = np.concatenate((magnitude[1:self.bin_index], magnitude[self.bin_index + 1:-1]))
        scale = np.sqrt(np.mean(unmodified ** 2))
        return max(float(scale) * self.delta_ratio, self.delta_floor)

    def embed(self, audio: np.ndarray, bits: np.ndarray, sample_rate: int = 16000) -> tuple[np.ndarray, WatermarkMetadata]:
        output, payload, required = validate_audio_payload(
            audio, bits, self.frame_length, self.hop_length, self.repetitions
        )
        if not 1 <= self.bin_index < self.frame_length // 2:
            raise ValueError("bin_index must address a non-DC, non-Nyquist FFT bin")
        schedule = repeated_schedule(payload, self.repetitions)
        for index in range(required):
            region = frame_slice(index, self.hop_length, self.frame_length)
            spectrum = np.fft.rfft(output[region].astype(np.float64))
            magnitude = np.abs(spectrum)
            delta = self._delta(magnitude)
            q = int(np.round(magnitude[self.bin_index] / delta))
            desired = int(schedule[index])
            if q % 2 != desired:
                lower = max(1, q - 1)
                upper = q + 1
                q = lower if abs(lower * delta - magnitude[self.bin_index]) <= abs(upper * delta - magnitude[self.bin_index]) else upper
                if q % 2 != desired:
                    q += 1
            phase = np.angle(spectrum[self.bin_index])
            spectrum[self.bin_index] = (q * delta) * np.exp(1j * phase)
            output[region] = np.fft.irfft(spectrum, n=self.frame_length).astype(np.float32)
        metadata = WatermarkMetadata(
            method="qim",
            version="qim-v3-pcm16",
            sample_rate=sample_rate,
            original_samples=len(audio),
            frame_length=self.frame_length,
            hop_length=self.hop_length,
            payload_bits=len(payload),
            repetitions=self.repetitions,
            parameters={"bin_index": self.bin_index, "delta_ratio": self.delta_ratio,
                        "delta_floor": self.delta_floor, "step_rule": "spectral_rms_excluding_target_dc_nyquist"},
        )
        return np.clip(output, -1.0, 1.0), metadata

    def extract(self, audio: np.ndarray, metadata: WatermarkMetadata | dict) -> np.ndarray:
        meta = metadata.to_dict() if isinstance(metadata, WatermarkMetadata) else metadata
        if meta["version"] != "qim-v3-pcm16":
            raise ValueError("unsupported QIM version; re-embed data with the current version")
        configured = QIMWatermarker(frame_length=meta["frame_length"], hop_length=meta["hop_length"],
                                   repetitions=meta["repetitions"], bin_index=meta["parameters"]["bin_index"],
                                   delta_ratio=meta["parameters"]["delta_ratio"],
                                   delta_floor=meta["parameters"].get("delta_floor", 1e-7))
        values = np.asarray(audio, dtype=np.float32).reshape(-1)
        observations = []
        count = meta["payload_bits"] * meta["repetitions"]
        for index in range(count):
            region = frame_slice(index, meta["hop_length"], meta["frame_length"])
            if region.stop > len(values):
                observations.append(0.5)
                continue
            spectrum_magnitude = np.abs(np.fft.rfft(values[region].astype(np.float64)))
            magnitude = spectrum_magnitude[meta["parameters"]["bin_index"]]
            delta = configured._delta(spectrum_magnitude)
            observations.append(int(np.round(magnitude / max(float(delta), 1e-12))) % 2)
        return majority_decode(np.asarray(observations), meta["payload_bits"], meta["repetitions"])

