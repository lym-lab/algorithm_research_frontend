"""Model-independent WAV experiment entry, with isolated baseline/model adapters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from watermark import WatermarkPipeline
from watermark.api import _check_model_embed, _load_model, _model_decode
from watermark.baseline import FRAME_SIZE, BANDS, MARKER, SAMPLE_RATE, _read_wav, _write_wav


class TrialUnavailable(ValueError):
    """The requested capacity or format cannot be supported by this backend."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Baseline:
    detection = True
    crc = True

    def __init__(self, strength):
        self.algorithm = WatermarkPipeline(strength=strength)

    @staticmethod
    def capacity(length, sample_count):
        raw = sample_count // FRAME_SIZE * len(BANDS)
        packet = length + len(MARKER) + 8
        return {"sync_bits": len(MARKER), "crc_bits": 8, "packet_bits": packet,
                "raw_carrier_slots": raw, "redundant_carrier_slots": max(0, raw - packet),
                "full_packet_repeats_theoretical": raw // packet}

    def embed(self, source, target, message, seed, sample_count):
        if len(message) not in (8, 32):
            raise TrialUnavailable("unsupported_payload", "Frozen DCT-QIM supports 8 or 32 bits.")
        try:
            return self.algorithm.embed(source, target, message, seed=seed)
        except ValueError as exc:
            cap = self.capacity(len(message), sample_count)
            if cap["raw_carrier_slots"] < cap["packet_bits"]:
                raise TrialUnavailable("capacity_short", str(exc)) from exc
            if "载体不足" in str(exc):
                raise TrialUnavailable("capacity_signal", str(exc)) from exc
            raise

    def extract(self, source, length, seed):
        if length not in (8, 32):
            raise TrialUnavailable("unsupported_payload", "Frozen DCT-QIM supports 8 or 32 bits.")
        return self.algorithm.extract(source, length, seed=seed)


class ExtendedQIM(Baseline):
    def __init__(self, strength):
        self.strength = strength

    def embed(self, source, target, message, seed, sample_count):
        from . import qim_extended

        if len(message) not in qim_extended.PAYLOAD_LENGTHS:
            raise TrialUnavailable("unsupported_payload", "Supported experimental lengths are 16, 24, 40 and 64.")
        try:
            return qim_extended.embed(source, target, message, self.strength)
        except ValueError as exc:
            cap = self.capacity(len(message), sample_count)
            if cap["raw_carrier_slots"] < cap["packet_bits"]:
                raise TrialUnavailable("capacity_short", str(exc)) from exc
            if "载体不足" in str(exc):
                raise TrialUnavailable("capacity_signal", str(exc)) from exc
            raise

    def extract(self, source, length, seed):
        from . import qim_extended

        if length not in qim_extended.PAYLOAD_LENGTHS:
            raise TrialUnavailable("unsupported_payload", "Unsupported experimental length.")
        return qim_extended.extract(source, length, self.strength)


class Lite:
    # The member-A contract exposes bits and optional confidence. No detector assumed.
    detection = False
    crc = False

    def __init__(self, checkpoint, mode):
        if mode not in ("fixed", "localized"):
            raise NotImplementedError(mode)
        self.api, self.checkpoint = _load_model(checkpoint)
        self.mode = mode

    @staticmethod
    def capacity(length, sample_count):
        return {}

    def checkpoint_metadata(self, role):
        from discretewm_lite.checkpoint import load_checkpoint

        model, metadata = load_checkpoint(self.checkpoint, "cpu")
        if model.config.sample_rate != SAMPLE_RATE:
            raise ValueError("Member A checkpoint must use 24 kHz audio.")
        if role == "formal" and (
            metadata.get("format_version") != 1 or metadata.get("stage") != 2
            or metadata.get("manipulator_trained") is not True
            or type(metadata.get("step")) is not int or metadata["step"] <= 0
        ):
            raise ValueError("Formal evaluation needs a trained Stage 2 checkpoint with format_version=1.")
        return {key: metadata.get(key) for key in ("format_version", "stage", "step", "manipulator_trained")}

    def options(self, seed):
        return {"seed": seed, "position_mode": self.mode, "checkpoint_path": self.checkpoint}

    def embed(self, source, target, message, seed, sample_count):
        # The evaluation retains honest imperfect outputs, including a failed clean
        # recovery. Deployment still uses the stage2 exact-verification pipeline.
        try:
            result = self.api.embed(str(source), str(target), message, **self.options(seed))
        except ValueError as exc:
            if str(exc).startswith("Insufficient capacity:"):
                raise TrialUnavailable("capacity_short", str(exc)) from exc
            raise
        _check_model_embed(result, target, len(message), self.mode)
        if len(_read_wav(target)) != sample_count:
            raise ValueError("Member A changed the sample count.")
        return result

    def extract(self, source, length, seed):
        try:
            result = _model_decode(self.api, source, length, self.options(seed))
        except ValueError as exc:
            if str(exc).startswith(("Insufficient capacity:", "Insufficient frames for requested bit_length")):
                raise TrialUnavailable("capacity_short", str(exc)) from exc
            raise
        bits = result["watermark"]
        result["candidate_bits"] = bits if "?" not in bits else None
        return result


class WavMark:
    """Public 32-bit fixed-window low-level inference, without pattern detection."""

    detection = False
    crc = False

    def __init__(self, checkpoint):
        if checkpoint is not None and not Path(checkpoint).is_file():
            raise FileNotFoundError(f"WavMark checkpoint does not exist: {checkpoint}")
        if checkpoint is None:
            raise FileNotFoundError("Supply a local copy of the official WavMark checkpoint.")
        import torch
        from wavmark.models.my_model import Model

        self.torch = torch
        torch.set_num_threads(1)
        restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
        parameters = restored.get("state_dict", restored)
        self.model = Model(16000, num_bit=32, n_fft=1000, hop_length=400, num_layers=8)
        self.model.load_state_dict(parameters)
        self.model.eval()

    @staticmethod
    def capacity(length, sample_count):
        return {}

    def _audio(self, source):
        samples = _read_wav(source)
        if len(samples) != SAMPLE_RATE:
            raise TrialUnavailable("unsupported_duration", "WavMark low-level mode requires exactly one second.")
        return self.torch.from_numpy(resample_poly(samples, 2, 3).astype(np.float32))[None]

    def embed(self, source, target, message, seed, sample_count):
        if len(message) != 32:
            raise TrialUnavailable("unsupported_payload", "WavMark low-level mode requires 32 bits.")
        host = self._audio(source)
        bits = self.torch.tensor([list(map(int, message))], dtype=self.torch.float32)
        with self.torch.inference_mode():
            encoded = self.model.encode(host, bits).view(-1).cpu().numpy()
        _write_wav(target, resample_poly(encoded, 3, 2))
        return {}

    def extract(self, source, length, seed):
        if length != 32:
            raise TrialUnavailable("unsupported_payload", "WavMark low-level mode requires 32 bits.")
        host = self._audio(source)
        with self.torch.inference_mode():
            predicted = self.model.decode(host).view(-1).cpu().numpy()
        raw = "".join("1" if value >= 0.5 else "0" for value in predicted)
        return {"watermark": raw, "candidate_bits": raw, "valid": None}


def create_backend(name, strength, checkpoint=None, position_mode="fixed"):
    if name == "baseline":
        return Baseline(strength)
    if name == "qim_extended":
        return ExtendedQIM(strength)
    if name == "discretewm_lite":
        return Lite(checkpoint, position_mode)
    if name == "wavmark":
        return WavMark(checkpoint)
    raise ValueError(f"Unknown backend: {name}")
