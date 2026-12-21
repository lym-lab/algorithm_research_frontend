"""Configuration objects shared by training and inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    sample_rate: int = 24_000
    n_fft: int = 400
    win_length: int = 400
    hop_length: int = 80
    hidden_dim: int = 64
    codebook_dim: int = 32
    num_codes: int = 128
    num_res_blocks: int = 3
    transformer_layers: int = 2
    transformer_heads: int = 4
    transformer_ff_dim: int = 256
    dropout: float = 0.0
    mask_ratio_min: float = 0.1
    mask_ratio_max: float = 0.5

    @property
    def num_frequencies(self) -> int:
        return self.n_fft // 2 + 1

    def validate(self) -> None:
        positive_ints = (
            "sample_rate", "n_fft", "win_length", "hop_length", "hidden_dim",
            "codebook_dim", "num_codes", "num_res_blocks", "transformer_layers",
            "transformer_heads", "transformer_ff_dim",
        )
        for name in positive_ints:
            if not isinstance(getattr(self, name), int) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.win_length > self.n_fft:
            raise ValueError("win_length must not exceed n_fft")
        if self.n_fft % 2:
            raise ValueError("n_fft must be even")
        if self.num_codes < 2:
            raise ValueError("num_codes must contain both even and odd IDs")
        if self.hidden_dim % 2:
            raise ValueError("hidden_dim must be even for sinusoidal positions")
        if self.hidden_dim % self.transformer_heads:
            raise ValueError("hidden_dim must be divisible by transformer_heads")
        if not 0.0 <= self.mask_ratio_min <= self.mask_ratio_max < 1.0:
            raise ValueError("mask ratios must satisfy 0 <= min <= max < 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any] | None) -> "ModelConfig":
        values = values or {}
        known = {item.name for item in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown model config keys: {sorted(unknown)}")
        config = cls(**values)
        config.validate()
        return config

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return cls.from_dict(data.get("model", data))
