"""VQ encoder, masked decoder, localizer, restorer and manipulator."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .blocks import ResidualConvBlock, SpectrogramBackbone


class VQEncoder(nn.Module):
    def __init__(
        self,
        num_frequencies: int,
        hidden_dim: int,
        codebook_dim: int,
        num_blocks: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.backbone = SpectrogramBackbone(
            num_frequencies, hidden_dim, num_blocks, codebook_dim, dropout
        )

    def forward(self, spectrogram: Tensor) -> Tensor:
        return self.backbone(spectrogram)


class MaskedDecoder(nn.Module):
    def __init__(
        self,
        num_frequencies: int,
        hidden_dim: int,
        codebook_dim: int,
        num_blocks: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_projection = nn.Conv1d(
            num_frequencies + codebook_dim, hidden_dim, kernel_size=1
        )
        self.blocks = nn.Sequential(
            *[ResidualConvBlock(hidden_dim, dropout) for _ in range(num_blocks)]
        )
        self.output_projection = nn.Conv1d(hidden_dim, num_frequencies, kernel_size=1)

    def forward(self, token_vectors: Tensor, masked_spectrogram: Tensor) -> Tensor:
        if token_vectors.shape[:2] != masked_spectrogram.shape[:2]:
            raise ValueError("Token and spectrogram frame counts differ")
        features = torch.cat([token_vectors, masked_spectrogram], dim=-1).transpose(1, 2)
        features = self.input_projection(features)
        features = self.blocks(features)
        return self.output_projection(features).transpose(1, 2)


class Localizer(nn.Module):
    def __init__(self, num_frequencies: int, hidden_dim: int, num_blocks: int, dropout: float = 0.0):
        super().__init__()
        self.backbone = SpectrogramBackbone(
            num_frequencies, hidden_dim, num_blocks, 1, dropout
        )

    def forward(self, spectrogram: Tensor) -> Tensor:
        return self.backbone(spectrogram).squeeze(-1)


class Restorer(nn.Module):
    def __init__(self, num_frequencies: int, hidden_dim: int, num_blocks: int, dropout: float = 0.0):
        super().__init__()
        self.backbone = SpectrogramBackbone(
            num_frequencies, hidden_dim, num_blocks, 1, dropout
        )

    def forward(self, spectrogram: Tensor) -> Tensor:
        return self.backbone(spectrogram).squeeze(-1)


class SinusoidalPositionEncoding(nn.Module):
    def forward(self, inputs: Tensor) -> Tensor:
        frames, channels = inputs.shape[1], inputs.shape[2]
        positions = torch.arange(frames, device=inputs.device, dtype=inputs.dtype).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, channels, 2, device=inputs.device, dtype=inputs.dtype)
            * (-math.log(10_000.0) / channels)
        )
        encoding = torch.zeros(1, frames, channels, device=inputs.device, dtype=inputs.dtype)
        encoding[..., 0::2] = torch.sin(positions * frequencies)
        encoding[..., 1::2] = torch.cos(positions * frequencies)
        return inputs + encoding


class Manipulator(nn.Module):
    """Non-autoregressive masked token predictor with a reserved mask token."""

    def __init__(
        self,
        num_codes: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        feedforward_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_codes = num_codes
        self.token_embedding = nn.Embedding(num_codes + 1, hidden_dim)
        self.position = SinusoidalPositionEncoding()
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.output = nn.Linear(hidden_dim, num_codes)

    def forward(self, token_ids: Tensor, mask: Tensor | None = None) -> Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, frames]")
        if mask is not None:
            if mask.shape != token_ids.shape or mask.dtype != torch.bool:
                raise ValueError("mask must be boolean with the same shape as token_ids")
            token_ids = token_ids.masked_fill(mask, self.num_codes)
        if token_ids.min() < 0 or token_ids.max() > self.num_codes:
            raise ValueError("token ID out of range")
        features = self.position(self.token_embedding(token_ids))
        return self.output(self.transformer(features))
