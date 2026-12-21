"""Frozen Python interface shared with member B's HTTP service."""

from __future__ import annotations

import os
from pathlib import Path

import torch

from .audio import read_pcm16_mono, write_pcm16_mono
from .checkpoint import load_checkpoint
from .selection import (
    manipulate_tokens,
    select_fixed_frames,
    select_localized_frames,
)

_DEFAULT_CHECKPOINT = Path("checkpoints/stage1.pt")


def _device() -> torch.device:
    requested = os.environ.get("DISCRETEWM_DEVICE", "auto").lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        return torch.device(requested)
    except Exception as exc:
        raise ValueError(f"Invalid DISCRETEWM_DEVICE: {requested}") from exc


def _checkpoint_path(checkpoint_path: str | None) -> Path:
    return Path(checkpoint_path) if checkpoint_path is not None else _DEFAULT_CHECKPOINT


def _validate_mode(position_mode: str) -> None:
    if position_mode not in {"fixed", "localized"}:
        raise NotImplementedError(f"Unsupported position_mode: {position_mode}")


def _load_for_audio(input_path: str, checkpoint_path: str | None):
    device = _device()
    model, metadata = load_checkpoint(_checkpoint_path(checkpoint_path), device)
    waveform = read_pcm16_mono(input_path, model.config.sample_rate).to(device)
    return model, metadata, waveform


def embed(
    input_path: str,
    output_path: str,
    watermark: str,
    *,
    seed: int = 42,
    position_mode: str = "fixed",
    checkpoint_path: str | None = None,
) -> dict:
    """Embed a binary watermark into discrete token parity and save a new WAV."""
    if not isinstance(watermark, str) or not watermark or set(watermark) - {"0", "1"}:
        raise ValueError("watermark must be a non-empty string containing only 0 and 1")
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    _validate_mode(position_mode)
    source = Path(input_path)
    destination = Path(output_path)
    if source.resolve() == destination.resolve():
        raise ValueError("output_path must not overwrite input_path")

    model, metadata, waveform = _load_for_audio(input_path, checkpoint_path)
    with torch.inference_mode():
        log_magnitude, phase = model.stft(waveform.unsqueeze(0))
        token_ids = model.encode(log_magnitude)["indices"]
        frame_indices = select_fixed_frames(token_ids.shape[1], len(watermark), seed)
        # In localized mode, embedding may choose positions; extraction never receives them.
        watermarked_tokens = manipulate_tokens(
            model,
            token_ids,
            frame_indices,
            watermark,
            use_manipulator=bool(metadata["manipulator_trained"]),
        )
        mask = torch.zeros_like(token_ids, dtype=torch.bool)
        mask[0, frame_indices] = True
        reconstructed = model.decode_tokens(watermarked_tokens, log_magnitude, mask)
        watermarked_waveform = model.stft.inverse(
            reconstructed, phase, waveform.numel()
        ).squeeze(0)

    actual_path = write_pcm16_mono(destination, watermarked_waveform, model.config.sample_rate)
    # Verify the actual serialized PCM16 file rather than trusting the in-memory tensor.
    verified = read_pcm16_mono(actual_path, model.config.sample_rate)
    if verified.numel() != waveform.numel():
        raise RuntimeError("PCM16 round-trip changed the audio length")
    return {
        "output_path": str(actual_path),
        "sample_rate": model.config.sample_rate,
        "bit_length": len(watermark),
        "duration_sec": waveform.numel() / model.config.sample_rate,
        "position_mode": position_mode,
    }


def extract(
    input_path: str,
    bit_length: int,
    *,
    seed: int = 42,
    position_mode: str = "fixed",
    checkpoint_path: str | None = None,
) -> dict:
    """Recover bits solely by re-reading the supplied WAV and model weights."""
    if not isinstance(bit_length, int) or isinstance(bit_length, bool) or bit_length <= 0:
        raise ValueError("bit_length must be a positive integer")
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    _validate_mode(position_mode)
    model, _, waveform = _load_for_audio(input_path, checkpoint_path)
    with torch.inference_mode():
        log_magnitude, _ = model.stft(waveform.unsqueeze(0))
        if position_mode == "fixed":
            frame_indices = select_fixed_frames(log_magnitude.shape[1], bit_length, seed)
        else:
            localizer_logits = model.localizer(log_magnitude)[0]
            frame_indices = select_localized_frames(localizer_logits, bit_length)
        restorer_logits = model.restorer(log_magnitude)[0, frame_indices]
        probabilities = restorer_logits.sigmoid()
        bits = (restorer_logits > 0).to(torch.int64).tolist()
        confidence = torch.where(
            probabilities >= 0.5, probabilities, 1.0 - probabilities
        ).mean().item()
    return {
        "watermark": "".join(str(bit) for bit in bits),
        "bit_length": bit_length,
        "position_mode": position_mode,
        "confidence": float(confidence),
    }
