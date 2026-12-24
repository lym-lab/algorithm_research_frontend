"""论文 3.4 节的两个损失项。"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .dsp import STFTConfig, stft


def a_weight(cfg: STFTConfig, n_bins: int, device=None) -> torch.Tensor:
    """A 计权的线性增益（按频点），均值归一到 1。

    人耳对 1–4 kHz 最敏感，对 <200 Hz 和 >10 kHz 明显迟钝。
    把保真损失按 A 计权加权后，模型会把同样的误差"挪"到听不出来的频段，
    于是客观 SNR 上升而主观听感不变——这是论文没有明说、但我们能利用的自由度。

    IEC 61672 的解析近似：
        R_A(f) = 12194^2 f^4 / ((f^2+20.6^2) sqrt((f^2+107.7^2)(f^2+737.9^2)) (f^2+12194^2))
        A(f) = 20 log10(R_A) + 2.0
    """
    freqs = torch.linspace(0, cfg.sample_rate / 2, n_bins, device=device).clamp_min(1.0)
    f2 = freqs**2
    ra = (12194.0**2 * f2**2) / (
        (f2 + 20.6**2)
        * torch.sqrt((f2 + 107.7**2) * (f2 + 737.9**2))
        * (f2 + 12194.0**2)
    )
    gain = 10 ** ((20 * torch.log10(ra.clamp_min(1e-12)) + 2.0) / 20)
    return gain / gain.mean()


def magnitude_mse(
    wav: torch.Tensor,
    wav_hat: torch.Tensor,
    cfg: STFTConfig,
    normalized: bool = True,
    weight: str = "none",
) -> torch.Tensor:
    """L1：幅度谱 MSE，约束不可感知性。

    **归一化是必须的**：论文用 lambda1=100，但它没说明幅度谱的量纲。
    若直接对原始幅度做 MSE，量级约 O(1)–O(100)，乘 100 后相对比特损失是 1000:1，
    保真项会压倒一切、ACC 直接塌到 50%（本项目实测）。

    这里除以 mean(|A|^2)，把损失变成"相对频谱误差"：
        normalized MSE = ||M' - M||^2 / ||M||^2 ≈ 10^(-SNR/10)
    于是 lambda1=100 的含义与论文一致：SNR 30 dB 时该项约 0.1，与比特损失同量级。
    """
    mag = stft(wav, cfg).abs()
    mag_hat = stft(wav_hat, cfg).abs()
    diff2 = (mag_hat - mag) ** 2
    if weight == "a":
        # (B, C, F, T) → 按频点加权
        w = a_weight(cfg, diff2.shape[-2], diff2.device).view(1, 1, -1, 1)
        diff2 = diff2 * w
    mse = diff2.flatten(1).mean(dim=1)
    if not normalized:
        return mse.mean()
    scale = (mag.flatten(1) ** 2).mean(dim=1).clamp_min(1e-8)
    return (mse / scale).mean()


def bit_loss(logits: torch.Tensor, bits: torch.Tensor, mode: str = "bce") -> torch.Tensor:
    """L2：比特恢复损失。

    论文写的是 MSE(w, w_hat)。实现上默认用 BCEWithLogits，数值更稳；
    传 mode="mse" 可回到论文的写法。两者在报告中都要说明。
    """
    bits = bits.float()
    if mode == "bce":
        return F.binary_cross_entropy_with_logits(logits, bits)
    if mode == "mse":
        return F.mse_loss(torch.sigmoid(logits), bits)
    raise ValueError(f"unknown bit loss mode: {mode}")


def total_loss(
    wav: torch.Tensor,
    wav_hat: torch.Tensor,
    logits_clean: torch.Tensor,
    logits_dist: torch.Tensor | None,
    bits: torch.Tensor,
    cfg: STFTConfig,
    lambda_embed: float = 100.0,
    lambda_bit: float = 1.0,
    bit_mode: str = "bce",
    fid_weight: str = "none",
):
    """L = 100 * L1 + (L2_clean + L2_dist) / 2，与论文一致。"""
    l_embed = magnitude_mse(wav, wav_hat, cfg, weight=fid_weight)
    if logits_dist is None:
        l_bit = bit_loss(logits_clean, bits, bit_mode)
    else:
        l_bit = 0.5 * (
            bit_loss(logits_clean, bits, bit_mode) + bit_loss(logits_dist, bits, bit_mode)
        )
    return lambda_embed * l_embed + lambda_bit * l_bit, {
        "embed": l_embed.detach(),
        "bit": l_bit.detach(),
    }
