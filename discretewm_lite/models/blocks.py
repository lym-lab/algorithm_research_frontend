"""Small convolutional building blocks used by the paper modules."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(1, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(1, channels),
        )
        self.activation = nn.GELU()

    def forward(self, inputs: Tensor) -> Tensor:
        return self.activation(inputs + self.block(inputs))


class SpectrogramBackbone(nn.Module):
    """Map [B, T, F] features to hidden features or per-frame logits."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_blocks: int,
        output_dim: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_projection = nn.Conv1d(input_dim, hidden_dim, kernel_size=1)
        self.blocks = nn.Sequential(
            *[ResidualConvBlock(hidden_dim, dropout) for _ in range(num_blocks)]
        )
        self.output_projection = (
            nn.Conv1d(hidden_dim, output_dim, kernel_size=1)
            if output_dim is not None else nn.Identity()
        )

    def forward(self, inputs: Tensor) -> Tensor:
        features = inputs.transpose(1, 2)
        features = self.input_projection(features)
        features = self.blocks(features)
        features = self.output_projection(features)
        return features.transpose(1, 2)


def random_frame_mask(
    batch_size: int,
    frames: int,
    ratio: float,
    device: torch.device,
) -> Tensor:
    """Select independent frames per sample, with at least one masked frame."""
    if frames < 2:
        raise ValueError("At least two STFT frames are required")
    if not 0.0 < ratio < 1.0:
        raise ValueError("mask ratio must be in (0, 1)")
    count = min(frames - 1, max(1, round(frames * ratio)))
    scores = torch.rand(batch_size, frames, device=device)
    indices = scores.topk(count, dim=1).indices
    mask = torch.zeros(batch_size, frames, dtype=torch.bool, device=device)
    return mask.scatter(1, indices, True)
