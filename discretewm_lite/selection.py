"""Reproducible frame selection and parity-constrained token manipulation."""

from __future__ import annotations

import hashlib

import torch
from torch import Tensor

from .models.model import DiscreteWMLite


def select_fixed_frames(frame_count: int, bit_length: int, seed: int) -> list[int]:
    """Select stable unique indices using only public extraction arguments.

    SHA-256 priorities avoid dependence on process state, filenames, caches or
    NumPy random-generator implementation details.
    """
    if frame_count <= 0:
        raise ValueError("Audio contains no STFT frames")
    if bit_length <= 0:
        raise ValueError("bit_length must be positive")
    if bit_length > frame_count:
        raise ValueError(
            f"Insufficient capacity: {bit_length} bits require {bit_length} frames, "
            f"but audio has only {frame_count}"
        )
    prefix = f"discretewm-lite:v1:{seed}:{bit_length}:{frame_count}:".encode()
    ranked = sorted(
        (hashlib.sha256(prefix + str(index).encode()).digest(), index)
        for index in range(frame_count)
    )
    return sorted(index for _, index in ranked[:bit_length])


def select_localized_frames(localizer_logits: Tensor, bit_length: int) -> list[int]:
    """Top-k localization, explicitly not a watermark-existence detector."""
    if localizer_logits.ndim != 1:
        raise ValueError("Expected localizer logits for one utterance")
    if bit_length > localizer_logits.numel():
        raise ValueError("Insufficient frames for requested bit_length")
    indices = localizer_logits.topk(bit_length).indices.tolist()
    return sorted(int(index) for index in indices)


def manipulate_tokens(
    model: DiscreteWMLite,
    token_ids: Tensor,
    frame_indices: list[int],
    bits: str,
    use_manipulator: bool,
) -> Tensor:
    """Force selected token IDs to have the requested parity.

    With a stage-2 checkpoint, a masked-token model supplies the candidates.
    Otherwise the explicitly documented nearest-same-parity fallback is used.
    """
    if len(frame_indices) != len(bits):
        raise ValueError("Each selected frame needs exactly one watermark bit")
    if token_ids.ndim != 2 or token_ids.shape[0] != 1:
        raise ValueError("Inference expects one utterance")
    result = token_ids.clone()
    indices = torch.tensor(frame_indices, device=token_ids.device, dtype=torch.long)
    desired = torch.tensor([int(bit) for bit in bits], device=token_ids.device)
    current = result[0, indices]
    mismatch = current % 2 != desired
    if not mismatch.any():
        return result

    if use_manipulator:
        mask = torch.zeros_like(token_ids, dtype=torch.bool)
        mask[0, indices] = True
        logits = model.manipulator(token_ids, mask)[0, indices]
        candidates = torch.arange(model.config.num_codes, device=token_ids.device)
        parity = candidates.unsqueeze(0) % 2 == desired.unsqueeze(1)
        logits = logits.masked_fill(~parity, torch.finfo(logits.dtype).min)
        replacement = logits.argmax(dim=-1)
    else:
        replacement = torch.stack([
            model.quantizer.nearest_with_parity(current[i : i + 1], int(desired[i]))
            for i in range(len(frame_indices))
        ]).squeeze(-1)
    result[0, indices] = torch.where(mismatch, replacement, current)
    if not torch.equal(result[0, indices] % 2, desired):
        raise RuntimeError("Internal error: token parity constraint was not satisfied")
    return result
