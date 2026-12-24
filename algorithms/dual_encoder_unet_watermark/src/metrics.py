"""评价指标：ACC 与 SNR。"""

from __future__ import annotations

import torch


@torch.no_grad()
def bit_accuracy(logits: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """逐比特准确率，返回标量张量。"""
    pred = (logits > 0).float() if logits.dtype.is_floating_point else logits.float()
    return (pred == bits.float()).float().mean()


@torch.no_grad()
def per_sample_accuracy(logits: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    pred = (logits > 0).float()
    return (pred == bits.float()).float().mean(dim=-1)


def snr_db(reference: torch.Tensor, estimate: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """10*log10(||ref||^2 / ||ref-est||^2)，按样本返回。"""
    ref = reference.reshape(reference.shape[0], -1)
    est = estimate.reshape(estimate.shape[0], -1)
    noise = ref - est
    num = (ref**2).sum(dim=1)
    den = (noise**2).sum(dim=1).clamp_min(eps)
    return 10.0 * torch.log10(num.clamp_min(eps) / den)
