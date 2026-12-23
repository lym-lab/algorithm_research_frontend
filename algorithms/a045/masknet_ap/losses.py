"""Paper Eq. 6-9 losses, with explicitly registered self-designed weights.

Paper-public: the four loss terms, the 513-sample / 0.01 quiet envelope, the
reg coefficients 0.001 and 0.1, Gaussian noise before detection, AudioSeal BCE,
and PerTh confidence maximisation.  The paper does not disclose the lambda
values, so all weights here are self-designed and recorded in the run config.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LossWeights:
    lambda_a: float = 1.0
    lambda_p: float = 1.0
    lambda_w: float = 20.0
    lambda_q: float = 2.0
    lambda_r: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def waveform_mse(y: torch.Tensor, x: torch.Tensor,
                 normalize: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Waveform MSE; return (normalised, raw).

    Normalisation by carrier power is a self-designed numerical conditioning
    factor.  It is a per-batch scalar and is absorbed into lambda_w; the raw
    paper-form MSE is always logged as well.
    """
    raw = F.mse_loss(y, x)
    if normalize:
        return raw / x.square().mean().clamp_min(1e-8), raw
    return raw, raw


def quiet_loss(x: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Paper Eq. 7 with a 513-sample box envelope of the clean carrier."""
    if masks.ndim != 3 or masks.shape[1] != 2:
        raise ValueError(f"masks must be (B, 2, T), got {tuple(masks.shape)}")
    envelope = F.avg_pool1d(x.abs(), 513, stride=1, padding=256)
    q = ((0.01 - envelope) / 0.01).clamp_min(0.0)
    return (masks.sum(dim=1) * q).mean()


def reg_loss(masks: torch.Tensor) -> torch.Tensor:
    """Paper Eq. 8: 0.001 E[m_A] + 0.1 E[m_P]."""
    if masks.ndim != 3 or masks.shape[1] != 2:
        raise ValueError(f"masks must be (B, 2, T), got {tuple(masks.shape)}")
    return 0.001 * masks[:, 0].mean() + 0.1 * masks[:, 1].mean()


def add_gaussian_noise(y: torch.Tensor, snr_db: float,
                       generator: torch.Generator | None = None
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """Additive Gaussian channel with per-clip SNR; returns (noisy, scale)."""
    noise = torch.randn(y.shape, generator=generator, dtype=y.dtype, device=y.device)
    signal_power = y.square().mean(dim=-1, keepdim=True)
    noise_power = noise.square().mean(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = (signal_power / (noise_power * 10.0 ** (snr_db / 10.0))).sqrt()
    return y + noise * scale, scale


def audio_presence_bce(presence_positive: torch.Tensor,
                       target: float = 1.0) -> torch.Tensor:
    """Balanced BCE over the AudioSeal presence windows of positive examples."""
    p = presence_positive.clamp(1e-6, 1.0 - 1e-6)
    target_t = torch.full_like(p, float(target))
    return F.binary_cross_entropy(p, target_t)


def perth_confidence_loss(c_raw: torch.Tensor) -> torch.Tensor:
    """Paper Eq. 9 P term: 1 - E[c_P], with c_P clipped for the loss only."""
    return 1.0 - c_raw.clamp(0.0, 1.0).mean()


def compose_total(loss_a: torch.Tensor, loss_p: torch.Tensor,
                  loss_w_norm: torch.Tensor, loss_q: torch.Tensor,
                  loss_r: torch.Tensor, weights: LossWeights) -> torch.Tensor:
    return (weights.lambda_a * loss_a + weights.lambda_p * loss_p
            + weights.lambda_w * loss_w_norm + weights.lambda_q * loss_q
            + weights.lambda_r * loss_r)