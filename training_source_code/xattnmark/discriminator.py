"""Multi-scale STFT discriminator (3 scales: 512/1024/2048) and hinge adversarial losses."""
from __future__ import annotations

from typing import Tuple

import torch
from torch import nn

from .vendor.conv import NormConv2d


def _get_2d_padding(kernel_size, dilation=(1, 1)):
    return (
        ((kernel_size[0] - 1) * dilation[0]) // 2,
        ((kernel_size[1] - 1) * dilation[1]) // 2,
    )


class DiscriminatorSTFT(nn.Module):
    def __init__(
        self,
        filters: int = 32,
        in_channels: int = 1,
        out_channels: int = 1,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        max_filters: int = 1024,
        filters_scale: int = 1,
        kernel_size: Tuple[int, int] = (3, 9),
        dilations: Tuple[int, ...] = (1, 2, 4),
        stride: Tuple[int, int] = (1, 2),
        normalized: bool = True,
        norm: str = "weight_norm",
        activation: str = "LeakyReLU",
        activation_params: dict = {"negative_slope": 0.2},
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.normalized = normalized
        self.in_channels = in_channels
        self.activation = getattr(nn, activation)(**activation_params)

        self.convs = nn.ModuleList()
        self.convs.append(
            NormConv2d(
                2 * in_channels,
                filters,
                kernel_size=kernel_size,
                padding=_get_2d_padding(kernel_size),
            )
        )
        in_chs = min(filters_scale * filters, max_filters)
        for i, dilation in enumerate(dilations):
            out_chs = min((filters_scale ** (i + 1)) * filters, max_filters)
            self.convs.append(
                NormConv2d(
                    in_chs,
                    out_chs,
                    kernel_size=kernel_size,
                    stride=stride,
                    dilation=(dilation, 1),
                    padding=_get_2d_padding(kernel_size, (dilation, 1)),
                    norm=norm,
                )
            )
            in_chs = out_chs
        out_chs = min((filters_scale ** (len(dilations) + 1)) * filters, max_filters)
        self.convs.append(
            NormConv2d(
                in_chs,
                out_chs,
                kernel_size=(kernel_size[0], kernel_size[0]),
                padding=_get_2d_padding((kernel_size[0], kernel_size[0])),
                norm=norm,
            )
        )
        self.conv_post = NormConv2d(
            out_chs,
            out_channels,
            kernel_size=(kernel_size[0], kernel_size[0]),
            padding=_get_2d_padding((kernel_size[0], kernel_size[0])),
            norm=norm,
        )

    def _stft(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        B, C, T = x.shape
        window = torch.hann_window(self.win_length, device=x.device, dtype=x.dtype)
        stft = torch.stft(
            x.reshape(B * C, T),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=False,
            normalized=self.normalized,
            return_complex=True,
        )
        stft = stft.reshape(B, C, stft.shape[-2], stft.shape[-1])
        stft = stft.mean(dim=1) if C != 1 else stft[:, 0]
        return torch.stack([stft.real, stft.imag], dim=1).permute(0, 1, 3, 2)

    def forward(self, x: torch.Tensor):
        fmap = []
        z = self._stft(x)
        for layer in self.convs:
            z = self.activation(layer(z))
            fmap.append(z)
        return self.conv_post(z), fmap


class MultiScaleSTFTDiscriminator(nn.Module):
    def __init__(
        self,
        filters: int = 32,
        in_channels: int = 1,
        out_channels: int = 1,
        n_ffts: Tuple[int, ...] = (512, 1024, 2048),
        hop_lengths: Tuple[int, ...] = (128, 256, 512),
        win_lengths: Tuple[int, ...] = (512, 1024, 2048),
        **kwargs,
    ):
        super().__init__()
        assert len(n_ffts) == len(hop_lengths) == len(win_lengths)
        self.discriminators = nn.ModuleList(
            [
                DiscriminatorSTFT(
                    filters,
                    in_channels=in_channels,
                    out_channels=out_channels,
                    n_fft=n_ffts[i],
                    hop_length=hop_lengths[i],
                    win_length=win_lengths[i],
                    **kwargs,
                )
                for i in range(len(n_ffts))
            ]
        )

    @property
    def num_discriminators(self) -> int:
        return len(self.discriminators)

    def forward(self, x: torch.Tensor):
        logits = []
        fmaps = []
        for disc in self.discriminators:
            logit, fmap = disc(x)
            logits.append(logit)
            fmaps.append(fmap)
        return logits, fmaps


def hinge_real_loss(x: torch.Tensor) -> torch.Tensor:
    return -torch.mean(torch.clamp(x - 1.0, max=0.0))


def hinge_fake_loss(x: torch.Tensor) -> torch.Tensor:
    return -torch.mean(torch.clamp(-x - 1.0, max=0.0))


def hinge_g_loss(x: torch.Tensor) -> torch.Tensor:
    return -x.mean()


class AdversarialLoss(nn.Module):
    """Wrapper around a discriminator to train it and compute generator losses."""

    def __init__(
        self,
        discriminator: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_type: str = "hinge",
        feature_matching: bool = True,
        normalize: bool = True,
    ):
        super().__init__()
        if loss_type != "hinge":
            raise ValueError(f"Unsupported loss_type: {loss_type}")
        self.discriminator = discriminator
        self.optimizer = optimizer
        self.loss_type = loss_type
        self.feature_matching = feature_matching
        self.normalize = normalize

    def train_adv(self, fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
        logits_fake, _ = self.discriminator(fake.detach())
        logits_real, _ = self.discriminator(real.detach())
        loss = fake.new_zeros(())
        n = len(logits_fake)
        for lf, lr in zip(logits_fake, logits_real):
            loss = loss + hinge_fake_loss(lf) + hinge_real_loss(lr)
        if self.normalize:
            loss = loss / n
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return loss

    def forward(self, fake: torch.Tensor, real: torch.Tensor):
        logits_fake, fmap_fake = self.discriminator(fake)
        with torch.no_grad():
            _, fmap_real = self.discriminator(real)
        adv = fake.new_zeros(())
        feat = fake.new_zeros(())
        n = len(logits_fake)
        for lf in logits_fake:
            adv = adv + hinge_g_loss(lf)
        if self.feature_matching:
            n_fmaps = 0
            for fm_fake, fm_real in zip(fmap_fake, fmap_real):
                assert len(fm_fake) == len(fm_real)
                for a, b in zip(fm_fake, fm_real):
                    feat = feat + torch.nn.functional.l1_loss(a.float(), b.float())
                    n_fmaps += 1
            if n_fmaps > 0:
                feat = feat / n_fmaps
        if self.normalize:
            adv = adv / n
        return adv, feat
