"""Small differentiable training-time attacks, separate from B's full evaluator."""

from __future__ import annotations

import torch
from torch import Tensor


def random_attack(waveform: Tensor, generator: torch.Generator | None = None) -> Tensor:
    """Randomly apply identity, gain, or Gaussian noise without changing alignment."""
    if waveform.ndim != 2:
        raise ValueError("waveform must have shape [batch, samples]")
    choice = torch.randint(0, 3, (1,), generator=generator).item()
    if choice == 0:
        return waveform
    if choice == 1:
        gain = torch.empty(waveform.shape[0], 1, device=waveform.device).uniform_(0.7, 1.2)
        return waveform * gain
    noise = torch.randn(waveform.shape, device=waveform.device)
    scale = torch.empty(waveform.shape[0], 1, device=waveform.device).uniform_(0.001, 0.01)
    return waveform + noise * scale
