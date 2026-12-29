"""Trainable SpeechTokenizer-like residual-vector-quantized speech codec."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class CodecConfig:
    sample_rate: int = 16_000
    strides: tuple[int, ...] = (5, 4, 4, 4)  # 320 samples / 20 ms at 16 kHz
    hidden_dim: int = 128
    embedding_dim: int = 1024
    num_codebooks: int = 8
    codebook_size: int = 1024
    commitment_weight: float = 0.25

    @property
    def hop_length(self) -> int:
        return prod(self.strides)


class ConvBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 5, padding=2),
            nn.GroupNorm(1, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, 3, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(x + self.net(x))


class ResidualVectorQuantizer(nn.Module):
    """Eight-stage RVQ with chunked nearest-neighbour assignment."""

    def __init__(self, dim: int, num_codebooks: int = 8, codebook_size: int = 1024,
                 commitment_weight: float = 0.25):
        super().__init__()
        self.dim = dim
        self.num_codebooks = num_codebooks
        self.commitment_weight = commitment_weight
        self.codebooks = nn.ModuleList([nn.Embedding(codebook_size, dim) for _ in range(num_codebooks)])
        for codebook in self.codebooks:
            nn.init.uniform_(codebook.weight, -1.0 / codebook_size, 1.0 / codebook_size)

    @staticmethod
    def _nearest(x: Tensor, weight: Tensor, chunk: int = 4096) -> Tensor:
        indices = []
        e2 = weight.pow(2).sum(dim=-1)[None]
        for part in x.split(chunk, dim=0):
            distance = part.pow(2).sum(dim=-1, keepdim=True) - 2 * part @ weight.t() + e2
            indices.append(distance.argmin(dim=-1))
        return torch.cat(indices)

    def forward(self, z: Tensor) -> dict[str, Tensor]:
        """Quantize ``[B, frames, D]`` and expose Q1 plus the full Q1:8 sum."""
        shape = z.shape
        residual = z.reshape(-1, self.dim)
        total_hard = torch.zeros_like(residual)
        first_hard = None
        indices, codebook_loss, commit_loss = [], z.new_zeros(()), z.new_zeros(())
        for i, codebook in enumerate(self.codebooks):
            idx = self._nearest(residual.detach(), codebook.weight)
            chosen = codebook(idx)
            if i == 0:
                first_hard = chosen
            codebook_loss = codebook_loss + F.mse_loss(chosen, residual.detach())
            commit_loss = commit_loss + F.mse_loss(residual, chosen.detach())
            total_hard = total_hard + chosen
            residual = residual - chosen.detach()
            indices.append(idx.reshape(shape[0], shape[1]))
        # Straight-through paths train the encoder while VQ losses train codebooks.
        full = z + (total_hard.reshape(shape) - z).detach()
        assert first_hard is not None
        q1 = z + (first_hard.reshape(shape) - z).detach()
        loss = (codebook_loss + self.commitment_weight * commit_loss) / self.num_codebooks
        return {"semantic": q1, "full": full, "indices": torch.stack(indices, dim=-1),
                "vq_loss": loss}

    def from_indices(self, indices: Tensor) -> Tensor:
        if indices.shape[-1] != self.num_codebooks:
            raise ValueError("last index dimension must equal num_codebooks")
        return sum(cb(indices[..., i]) for i, cb in enumerate(self.codebooks))


class SpeechCodec(nn.Module):
    """Waveform codec whose Q1 and Q1:8 embeddings satisfy DiffAnon's contract."""

    def __init__(self, cfg: CodecConfig | None = None):
        super().__init__()
        self.cfg = cfg or CodecConfig()
        channels = [self.cfg.hidden_dim * min(2 ** i, 4) for i in range(len(self.cfg.strides))]
        enc = []
        in_ch = 1
        for stride, out_ch in zip(self.cfg.strides, channels):
            enc += [nn.Conv1d(in_ch, out_ch, stride, stride=stride), ConvBlock(out_ch)]
            in_ch = out_ch
        enc.append(nn.Conv1d(in_ch, self.cfg.embedding_dim, 1))
        self.encoder = nn.Sequential(*enc)
        self.rvq = ResidualVectorQuantizer(
            self.cfg.embedding_dim, self.cfg.num_codebooks, self.cfg.codebook_size,
            self.cfg.commitment_weight,
        )
        dec = [nn.Conv1d(self.cfg.embedding_dim, channels[-1], 1)]
        reversed_channels = list(reversed(channels))
        for i, stride in enumerate(reversed(self.cfg.strides)):
            in_ch = reversed_channels[i]
            out_ch = reversed_channels[i + 1] if i + 1 < len(reversed_channels) else 1
            dec.append(ConvBlock(in_ch))
            dec.append(nn.ConvTranspose1d(in_ch, out_ch, stride, stride=stride))
            if out_ch != 1:
                dec.append(nn.SiLU())
        self.decoder = nn.Sequential(*dec)

    def _pad(self, waveform: Tensor) -> tuple[Tensor, int]:
        if waveform.ndim == 1:
            waveform = waveform[None]
        original = waveform.shape[-1]
        missing = (-original) % self.cfg.hop_length
        if missing:
            waveform = F.pad(waveform, (0, missing))
        return waveform, original

    def encode(self, waveform: Tensor) -> dict[str, Tensor | int]:
        waveform, original = self._pad(waveform)
        z = self.encoder(waveform[:, None]).transpose(1, 2)
        result: dict[str, Tensor | int] = self.rvq(z)
        result["length"] = original
        return result

    def decode(self, full_embedding: Tensor, length: int | None = None) -> Tensor:
        waveform = torch.tanh(self.decoder(full_embedding.transpose(1, 2))[:, 0])
        return waveform[..., :length] if length is not None else waveform

    def forward(self, waveform: Tensor) -> dict[str, Tensor | int]:
        encoded = self.encode(waveform)
        encoded["waveform"] = self.decode(encoded["full"], int(encoded["length"]))  # type: ignore[arg-type]
        return encoded


def multiscale_stft_loss(reference: Tensor, estimate: Tensor,
                         fft_sizes: Sequence[int] = (256, 512, 1024)) -> Tensor:
    """Spectral convergence plus log-magnitude loss for codec pretraining."""
    length = min(reference.shape[-1], estimate.shape[-1])
    reference, estimate = reference[..., :length], estimate[..., :length]
    loss = F.l1_loss(estimate, reference)
    for n_fft in fft_sizes:
        if length < n_fft:
            continue
        window = torch.hann_window(n_fft, device=reference.device, dtype=reference.dtype)
        a = torch.stft(reference, n_fft, n_fft // 4, n_fft, window, return_complex=True).abs()
        b = torch.stft(estimate, n_fft, n_fft // 4, n_fft, window, return_complex=True).abs()
        convergence = (a - b).norm() / a.norm().clamp_min(1e-7)
        logmag = F.l1_loss((a + 1e-5).log(), (b + 1e-5).log())
        loss = loss + convergence + logmag
    return loss / (1 + 2 * len(fft_sizes))
