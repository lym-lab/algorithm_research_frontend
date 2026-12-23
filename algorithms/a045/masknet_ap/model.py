"""Independent A045 reimplementation of the paper's lightweight MaskNet router.

This module does not import or load the authors' historical ``MaskNet`` class or
``masknet.pt`` checkpoint.  It implements only the public paper description:
a sample-wise two-channel mask predicted from the carrier, followed by Eq. 5.

Paper-public: lightweight 1D-CNN, two output channels in [0, 1], sample-wise
routing.  Self-designed: channel width, depth, kernel, activation, initialisation
and the use of a final zero bias.  The 24/4/9 configuration is deliberately
different from this project's historical diagnostic router (32/3/15); neither
configuration is the authors' undisclosed architecture.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class RouterConfig:
    channels: int = 24
    layers: int = 4
    kernel_size: int = 9
    activation: str = "sigmoid"

    def __post_init__(self) -> None:
        if self.layers < 2:
            raise ValueError("layers must be >= 2")
        if self.kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        if self.activation not in {"sigmoid", "relu"}:
            raise ValueError("activation must be sigmoid or relu")
        if self.channels <= 0:
            raise ValueError("channels must be positive")

    def to_dict(self) -> dict:
        return asdict(self)


class MaskNetAP(nn.Module):
    """Carrier -> two sample-wise masks ``m_A`` and ``m_P``.

    Architecture (self-designed, paper-style):
      Conv1d(1 -> C, k) -> ReLU -> ... -> Conv1d(C -> 2, k) -> sigmoid
    All convolutions are centred with padding=k//2, so the output length equals
    the carrier length.  The final layer is exposed as ``out`` for per-channel
    gradient diagnostics.
    """

    def __init__(self, config: RouterConfig | None = None) -> None:
        super().__init__()
        self.config = config or RouterConfig()
        layers: list[nn.Module] = []
        for index in range(self.config.layers):
            in_channels = 1 if index == 0 else self.config.channels
            out_channels = 2 if index == self.config.layers - 1 else self.config.channels
            conv = nn.Conv1d(
                in_channels,
                out_channels,
                self.config.kernel_size,
                padding=self.config.kernel_size // 2,
            )
            layers.append(conv)
            if index < self.config.layers - 1:
                layers.append(nn.ReLU())
        self.layers = nn.Sequential(*layers)
        final = self.layers[-1]
        if isinstance(final, nn.Conv1d):
            nn.init.zeros_(final.bias)

    @property
    def out(self) -> nn.Conv1d:
        final = self.layers[-1]
        if not isinstance(final, nn.Conv1d):
            raise RuntimeError("final layer is not Conv1d")
        return final

    def forward(self, carrier: torch.Tensor) -> torch.Tensor:
        if carrier.ndim != 3 or carrier.shape[1] != 1:
            raise ValueError(f"carrier must be (B, 1, T), got {tuple(carrier.shape)}")
        logits = self.layers(carrier)
        if self.config.activation == "sigmoid":
            masks = torch.sigmoid(logits)
        else:
            masks = torch.relu(logits)
        if masks.shape != (carrier.shape[0], 2, carrier.shape[2]):
            raise RuntimeError(f"router output shape {tuple(masks.shape)}")
        return masks

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def route(carrier: torch.Tensor, residual_a: torch.Tensor,
          residual_p: torch.Tensor, masks: torch.Tensor,
          clamp: bool = True) -> torch.Tensor:
    """Paper Eq. 5: x_tilde = x + m_A * delta_A + m_P * delta_P."""
    if masks.shape[1] != 2:
        raise ValueError(f"masks must have two channels, got {tuple(masks.shape)}")
    if residual_a.shape != carrier.shape or residual_p.shape != carrier.shape:
        raise ValueError("residuals must match the carrier shape")
    y = carrier + masks[:, :1] * residual_a + masks[:, 1:2] * residual_p
    return y.clamp(-1.0, 1.0) if clamp else y