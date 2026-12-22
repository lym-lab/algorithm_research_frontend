from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class NVAEConfig:
    embedding_dim: int = 192
    latent_groups: int = 8
    latent_dim: int = 16
    hidden_dim: int = 128
    encoder_dim: int = 128
    free_bits: float = 0.02
    spectral_coefficient: float = 0.001


class QuantileNormalizer(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        lower_quantile: float = 0.005,
        upper_quantile: float = 0.995,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.register_buffer("lower", torch.full((embedding_dim,), -1.0))
        self.register_buffer("upper", torch.full((embedding_dim,), 1.0))

    @torch.no_grad()
    def fit(self, values: torch.Tensor) -> None:
        lower = torch.quantile(
            values.float(),
            self.lower_quantile,
            dim=0,
        )
        upper = torch.quantile(
            values.float(),
            self.upper_quantile,
            dim=0,
        )
        span = (upper - lower).clamp_min(1e-5)
        self.lower.copy_(lower)
        self.upper.copy_(lower + span)

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        values = values.float().clamp(self.lower, self.upper)
        return 2.0 * (values - self.lower) / (self.upper - self.lower) - 1.0

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        return (values + 1.0) * 0.5 * (self.upper - self.lower) + self.lower


class ResidualConvBlock1D(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.0):
        super().__init__()
        padding = dilation
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
        )
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        residual = values
        values = F.silu(self.norm1(values))
        values = self.conv1(values)
        values = self.dropout(values)
        values = F.silu(self.norm2(values))
        values = self.conv2(values)
        return values + residual


class SpeakerEncoder(nn.Module):
    def __init__(self, embedding_dim: int, hidden_dim: int, encoder_dim: int):
        super().__init__()
        self.projection = nn.Conv1d(1, hidden_dim, kernel_size=5, padding=2)
        self.blocks = nn.Sequential(
            ResidualConvBlock1D(hidden_dim, dilation=1),
            ResidualConvBlock1D(hidden_dim, dilation=2),
            ResidualConvBlock1D(hidden_dim, dilation=4),
            ResidualConvBlock1D(hidden_dim, dilation=8),
        )
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.output = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_dim * 8, encoder_dim),
            nn.LayerNorm(encoder_dim),
            nn.SiLU(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = values.unsqueeze(1)
        values = self.projection(values)
        values = self.blocks(values)
        values = self.pool(values)
        return self.output(values)


class SpeakerDecoder(nn.Module):
    def __init__(self, total_latent_dim: int, hidden_dim: int, embedding_dim: int):
        super().__init__()
        self.input = nn.Linear(total_latent_dim, hidden_dim)
        self.residual = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.residual_norm = nn.LayerNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.input(values))
        hidden = hidden + self.residual(hidden)
        hidden = F.silu(self.residual_norm(hidden))
        return self.output(hidden)


class HierarchicalSpeakerNVAE(nn.Module):
    def __init__(self, config: NVAEConfig | None = None):
        super().__init__()
        self.config = config or NVAEConfig()
        cfg = self.config
        self.normalizer = QuantileNormalizer(cfg.embedding_dim)
        self.encoder = SpeakerEncoder(
            cfg.embedding_dim,
            cfg.hidden_dim,
            cfg.encoder_dim,
        )

        self.posterior_heads = nn.ModuleList()
        self.prior_heads = nn.ModuleList()
        for group in range(cfg.latent_groups):
            posterior_input = cfg.encoder_dim + group * cfg.latent_dim
            self.posterior_heads.append(
                nn.Sequential(
                    nn.Linear(posterior_input, cfg.hidden_dim),
                    nn.SiLU(),
                    nn.Linear(cfg.hidden_dim, cfg.latent_dim * 2),
                )
            )
            if group == 0:
                self.prior_heads.append(nn.Identity())
            else:
                self.prior_heads.append(
                    nn.Sequential(
                        nn.Linear(group * cfg.latent_dim, cfg.hidden_dim),
                        nn.SiLU(),
                        nn.Linear(cfg.hidden_dim, cfg.latent_dim * 2),
                    )
                )

        self.decoder = SpeakerDecoder(
            cfg.latent_groups * cfg.latent_dim,
            cfg.hidden_dim,
            cfg.embedding_dim,
        )

    def _split_parameters(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_variance = values.chunk(2, dim=-1)
        return mean, log_variance.clamp(-8.0, 4.0)

    def encode(
        self,
        normalized_embeddings: torch.Tensor,
        sample: bool = False,
    ) -> dict[str, Any]:
        encoded = self.encoder(normalized_embeddings)
        previous = normalized_embeddings.new_zeros(
            normalized_embeddings.shape[0],
            0,
        )
        latents: list[torch.Tensor] = []
        posterior_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        prior_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

        for group, posterior_head in enumerate(self.posterior_heads):
            posterior_output = posterior_head(torch.cat([encoded, previous], dim=-1))
            posterior_mean, posterior_log_variance = self._split_parameters(
                posterior_output
            )
            if group == 0:
                prior_mean = torch.zeros_like(posterior_mean)
                prior_log_variance = torch.zeros_like(posterior_log_variance)
            else:
                prior_output = self.prior_heads[group](previous)
                prior_mean, prior_log_variance = self._split_parameters(prior_output)

            latent = posterior_mean
            if sample:
                latent = posterior_mean + torch.exp(
                    0.5 * posterior_log_variance
                ) * torch.randn_like(posterior_mean)

            latents.append(latent)
            posterior_pairs.append((posterior_mean, posterior_log_variance))
            prior_pairs.append((prior_mean, prior_log_variance))
            previous = torch.cat([previous, latent], dim=-1)

        return {
            "latents": latents,
            "posterior": posterior_pairs,
            "prior": prior_pairs,
        }

    def decode_latents(self, latents: list[torch.Tensor]) -> torch.Tensor:
        return self.decoder(torch.cat(latents, dim=-1))

    def sample_prior(
        self,
        num_samples: int,
        device: torch.device | str | None = None,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        device = device or self.normalizer.lower.device
        previous = torch.zeros(num_samples, 0, device=device)
        latents: list[torch.Tensor] = []
        for group in range(self.config.latent_groups):
            if group == 0:
                mean = torch.zeros(
                    num_samples,
                    self.config.latent_dim,
                    device=device,
                )
                log_variance = torch.zeros_like(mean)
            else:
                mean, log_variance = self._split_parameters(
                    self.prior_heads[group](previous)
                )
            latent = (
                mean
                + torch.exp(0.5 * log_variance)
                * torch.randn_like(mean)
                * float(temperature)
            )
            latents.append(latent)
            previous = torch.cat([previous, latent], dim=-1)
        normalized = self.decode_latents(latents)
        embeddings = self.normalizer.denormalize(normalized)
        return embeddings, latents

    def forward_diagnostics(
        self,
        embeddings: torch.Tensor,
    ) -> dict[str, Any]:
        normalized = self.normalizer.normalize(embeddings)
        encoded = self.encoder(normalized)
        batch_size = normalized.shape[0]
        previous = normalized.new_zeros(batch_size, 0)
        latents: list[torch.Tensor] = []
        posterior: list[tuple[torch.Tensor, torch.Tensor]] = []
        prior: list[tuple[torch.Tensor, torch.Tensor]] = []
        reconstruction_terms = []

        for group, posterior_head in enumerate(self.posterior_heads):
            posterior_output = posterior_head(torch.cat([encoded, previous], dim=-1))
            posterior_mean, posterior_log_variance = self._split_parameters(
                posterior_output
            )
            if group == 0:
                prior_mean = torch.zeros_like(posterior_mean)
                prior_log_variance = torch.zeros_like(posterior_log_variance)
            else:
                prior_mean, prior_log_variance = self._split_parameters(
                    self.prior_heads[group](previous)
                )
            latent = posterior_mean + torch.exp(
                0.5 * posterior_log_variance
            ) * torch.randn_like(posterior_mean)
            latents.append(latent)
            posterior.append((posterior_mean, posterior_log_variance))
            prior.append((prior_mean, prior_log_variance))
            previous = torch.cat([previous, latent], dim=-1)

        reconstructed_normalized = self.decode_latents(latents)
        mse = F.mse_loss(
            reconstructed_normalized,
            normalized,
            reduction="none",
        ).sum(dim=-1)
        kl_terms = []
        free_bits = 0.0
        for (q_mean, q_log_var), (p_mean, p_log_var) in zip(posterior, prior):
            kl_dims = 0.5 * (
                torch.exp(q_log_var - p_log_var)
                + (q_mean - p_mean).pow(2) * torch.exp(-p_log_var)
                - 1.0
                + p_log_var
                - q_log_var
            )
            kl_mean_per_dim = kl_dims.mean(dim=0)
            constrained = torch.clamp(
                kl_mean_per_dim,
                min=self.config.free_bits,
            )
            kl_terms.append(constrained.sum())
            free_bits = free_bits + kl_mean_per_dim.sum()

        kl_total = torch.stack(kl_terms).sum()
        free_bits_total = torch.stack([term.detach() for term in kl_terms]).sum()
        spectral = self.spectral_norm_penalty()
        return {
            "loss": mse.mean() + kl_total + self.config.spectral_coefficient * spectral,
            "reconstruction": mse.mean(),
            "kl": kl_total,
            "freebits": free_bits_total,
            "spectral": spectral,
            "reconstruction_embeddings": self.normalizer.denormalize(
                reconstructed_normalized
            ),
        }

    def spectral_norm_penalty(self) -> torch.Tensor:
        penalty = self.decoder.input.weight.new_zeros(())
        for layer in (self.decoder.input, self.decoder.output):
            weight = layer.weight
            left = torch.ones(
                weight.shape[0],
                device=weight.device,
                dtype=weight.dtype,
            )
            left = left / left.norm().clamp_min(1e-6)
            right = weight.transpose(0, 1) @ left
            right = right / right.norm().clamp_min(1e-6)
            left = weight @ right
            sigma = torch.dot(left, left).sqrt().clamp_min(1e-6)
            penalty = penalty + sigma
        return penalty / 2.0

    @torch.no_grad()
    def anonymize(
        self,
        embeddings: torch.Tensor,
        strength: int = 8,
        generator: torch.Generator | None = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        strength = int(max(0, min(self.config.latent_groups, strength)))
        normalized = self.normalizer.normalize(embeddings)
        encoded = self.encoder(normalized)
        batch_size = normalized.shape[0]

        prior_latents: list[torch.Tensor] = []
        prior_previous = normalized.new_zeros(batch_size, 0)
        for group in range(self.config.latent_groups):
            if group == 0:
                mean = torch.zeros(
                    batch_size,
                    self.config.latent_dim,
                    device=normalized.device,
                )
                log_variance = torch.zeros_like(mean)
            else:
                mean, log_variance = self._split_parameters(
                    self.prior_heads[group](prior_previous)
                )
            noise = torch.randn(
                mean.shape,
                generator=generator,
                device=mean.device,
                dtype=mean.dtype,
            )
            latent = (
                mean
                + torch.exp(0.5 * log_variance) * noise * float(temperature)
            )
            prior_latents.append(latent)
            prior_previous = torch.cat([prior_previous, latent], dim=-1)

        posterior_latents: list[torch.Tensor] = []
        posterior_previous = normalized.new_zeros(batch_size, 0)
        for group, posterior_head in enumerate(self.posterior_heads):
            mean, _ = self._split_parameters(
                posterior_head(torch.cat([encoded, posterior_previous], dim=-1))
            )
            posterior_latents.append(mean)
            posterior_previous = torch.cat([posterior_previous, mean], dim=-1)

        mixed_latents = [
            prior_latents[group] if group < strength else posterior_latents[group]
            for group in range(self.config.latent_groups)
        ]
        decoded = self.decode_latents(mixed_latents)
        return self.normalizer.denormalize(decoded)

    @torch.no_grad()
    def reconstruct(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.anonymize(embeddings, strength=0)

    def checkpoint(self, history: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "model_type": "HierarchicalSpeakerNVAE",
            "config": asdict(self.config),
            "state_dict": self.state_dict(),
            "history": history or {},
        }

    @classmethod
    def from_checkpoint(
        cls,
        path: str,
        map_location: str = "cpu",
    ) -> "HierarchicalSpeakerNVAE":
        payload = torch.load(path, map_location=map_location)
        model = cls(NVAEConfig(**payload["config"]))
        model.load_state_dict(payload["state_dict"])
        model.eval()
        return model
