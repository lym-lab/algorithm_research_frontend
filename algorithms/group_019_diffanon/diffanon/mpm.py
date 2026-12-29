"""Masked Prosody Model compatible with DiffAnon's 256-D condition."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .audio import prosody_observations


@dataclass
class MPMConfig:
    input_dim: int = 3  # normalized log-F0, normalized log-energy, V/UV
    hidden_dim: int = 256
    layers: int = 6
    heads: int = 8
    dropout: float = 0.1
    mask_probability: float = 0.30
    mask_span: int = 5
    sample_rate: int = 16_000
    hop_length: int = 320
    frame_length: int = 640


class MaskedProsodyModel(nn.Module):
    """Contextual prosody encoder pretrained by masked feature reconstruction."""

    def __init__(self, cfg: MPMConfig | None = None):
        super().__init__()
        self.cfg = cfg or MPMConfig()
        self.input = nn.Linear(self.cfg.input_dim, self.cfg.hidden_dim)
        self.mask_embedding = nn.Parameter(torch.zeros(self.cfg.hidden_dim))
        groups = min(16, self.cfg.hidden_dim)
        while self.cfg.hidden_dim % groups:
            groups -= 1
        self.position = nn.Conv1d(self.cfg.hidden_dim, self.cfg.hidden_dim, 15,
                                  padding=7, groups=groups)
        layer = nn.TransformerEncoderLayer(
            self.cfg.hidden_dim, self.cfg.heads, 4 * self.cfg.hidden_dim,
            self.cfg.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, self.cfg.layers)
        self.norm = nn.LayerNorm(self.cfg.hidden_dim)
        self.predictor = nn.Linear(self.cfg.hidden_dim, self.cfg.input_dim)

    def sample_mask(self, batch: int, frames: int, device: torch.device) -> Tensor:
        starts = torch.rand(batch, frames, device=device) < (
            self.cfg.mask_probability / max(self.cfg.mask_span, 1)
        )
        mask = starts
        for offset in range(1, self.cfg.mask_span):
            mask = mask | F.pad(starts[:, :-offset], (offset, 0), value=False)
        # Every sequence needs at least one supervised location.
        empty = ~mask.any(dim=1)
        if empty.any():
            mask[empty, torch.randint(frames, (int(empty.sum()),), device=device)] = True
        return mask

    def encode_observations(self, observations: Tensor, mask: Tensor | None = None) -> Tensor:
        h = self.input(observations)
        if mask is not None:
            h = torch.where(mask[..., None], self.mask_embedding[None, None], h)
        h = h + F.gelu(self.position(h.transpose(1, 2)).transpose(1, 2))
        return self.norm(self.encoder(h))

    def encode_waveform(self, waveform: Tensor) -> Tensor:
        observations = prosody_observations(
            waveform, self.cfg.sample_rate, self.cfg.hop_length, self.cfg.frame_length
        )
        return self.encode_observations(observations)

    def forward(self, observations: Tensor, mask: Tensor | None = None) -> dict[str, Tensor]:
        if mask is None:
            mask = self.sample_mask(observations.shape[0], observations.shape[1], observations.device)
        latent = self.encode_observations(observations, mask)
        return {"latent": latent, "prediction": self.predictor(latent), "mask": mask}


def masked_prosody_loss(output: dict[str, Tensor], target: Tensor) -> Tensor:
    mask = output["mask"]
    prediction = output["prediction"]
    if not mask.any():
        return prediction.sum() * 0
    # Pitch/energy regression and V/UV binary classification.
    continuous = F.smooth_l1_loss(prediction[..., :2][mask], target[..., :2][mask])
    voicing = F.binary_cross_entropy_with_logits(prediction[..., 2][mask], target[..., 2][mask])
    return continuous + voicing
