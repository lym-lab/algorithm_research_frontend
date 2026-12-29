"""DiffAnon denoiser matching the architecture described in arXiv:2604.26281."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class DiffAnonConfig:
    embedding_dim: int = 1024
    prosody_dim: int = 256
    speaker_dim: int = 256
    # Optional hierarchical conditions. Zero keeps the original checkpoint
    # architecture and state-dict layout unchanged.
    rhythm_dim: int = 0
    phone_vocab_size: int = 0
    ssl_dim: int = 0
    ssl_model_id: str = ""
    phone_vocab_id: str = ""
    dialogue_context_dim: int = 0
    dialogue_context_id: str = ""
    channels: int = 1024
    blocks: int = 40
    kernel_size: int = 5
    diffusion_steps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    cond_drop_all: float = 0.50
    cond_drop_prosody: float = 0.30
    cond_drop_prosody_and_speaker: float = 0.20


def _timestep_embedding(t: Tensor, dim: int) -> Tensor:
    """Sinusoidal timestep embeddings, with an odd-dimension safe path."""
    half = dim // 2
    scale = torch.log(torch.tensor(10000.0, device=t.device)) / max(half - 1, 1)
    freqs = torch.exp(-scale * torch.arange(half, device=t.device, dtype=torch.float32))
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, 1))
    return emb


class ResidualBlock(nn.Module):
    """One non-dilated WaveNet-style block with additive conditioning."""

    def __init__(self, cfg: DiffAnonConfig):
        super().__init__()
        pad = cfg.kernel_size // 2
        self.conv = nn.Conv1d(cfg.channels, 2 * cfg.channels, cfg.kernel_size, padding=pad)
        self.out = nn.Conv1d(cfg.channels, 2 * cfg.channels, 1)
        self.timestep = nn.Linear(cfg.channels, cfg.channels)
        # In the paper the semantic Q1 condition is added directly to the
        # latent representation at every block.  The identity path is used
        # for the production (1024 -> 1024) configuration; the projection only
        # keeps nonstandard smoke configurations well-defined.
        self.semantic = (nn.Identity() if cfg.embedding_dim == cfg.channels
                         else nn.Conv1d(cfg.embedding_dim, cfg.channels, 1, bias=False))

    def forward(self, h: Tensor, t_emb: Tensor, semantic: Tensor) -> Tensor:
        h = h + self.timestep(t_emb)[:, :, None] + self.semantic(semantic)
        y = self.conv(h)
        gate, filt = y.chunk(2, dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filt)
        residual, skip = self.out(y).chunk(2, dim=1)
        return (h + residual) / 1.41421356237, skip


class DiffAnon(nn.Module):
    """Conditional x0-prediction diffusion network.

    Inputs use ``[batch, frames, channels]`` layout at the public boundary;
    internally convolutions use the conventional ``[batch, channels, frames]``.
    ``semantic`` is Q1, while ``target`` is the full Q1:8 codec embedding.
    """

    def __init__(self, cfg: Optional[DiffAnonConfig] = None):
        super().__init__()
        self.cfg = cfg or DiffAnonConfig()
        if (self.cfg.dialogue_context_dim > 0) != bool(self.cfg.dialogue_context_id):
            raise ValueError(
                "dialogue_context_dim and dialogue_context_id must be configured together"
            )
        c = self.cfg.channels
        self.input = nn.Conv1d(self.cfg.embedding_dim, c, 1)
        self.time_mlp = nn.Sequential(
            nn.Linear(c, 4 * c), nn.SiLU(), nn.Linear(4 * c, c)
        )
        self.prosody_proj = nn.Conv1d(self.cfg.prosody_dim, c, 1)
        self.speaker_proj = nn.Conv1d(self.cfg.speaker_dim, c, 1)
        self.rhythm_proj = (nn.Conv1d(self.cfg.rhythm_dim, c, 1)
                            if self.cfg.rhythm_dim > 0 else None)
        self.phone_embedding = (nn.Embedding(self.cfg.phone_vocab_size, c, padding_idx=0)
                                if self.cfg.phone_vocab_size > 0 else None)
        self.structure_proj = (nn.Conv1d(2, c, 1)
                               if self.cfg.phone_vocab_size > 0 else None)
        self.ssl_proj = (nn.Conv1d(self.cfg.ssl_dim, c, 1)
                         if self.cfg.ssl_dim > 0 else None)
        self.dialogue_context_proj = (
            nn.Conv1d(self.cfg.dialogue_context_dim, c, 1)
            if self.cfg.dialogue_context_dim > 0 else None
        )
        self.blocks = nn.ModuleList([ResidualBlock(self.cfg) for _ in range(self.cfg.blocks)])
        self.output = nn.Sequential(nn.SiLU(), nn.Conv1d(c, self.cfg.embedding_dim, 1))

    def forward(
        self,
        x_t: Tensor,
        timestep: Tensor,
        semantic: Tensor,
        prosody: Optional[Tensor] = None,
        speaker: Optional[Tensor] = None,
        rhythm: Optional[Tensor] = None,
        phone_ids: Optional[Tensor] = None,
        word_position: Optional[Tensor] = None,
        word_boundary: Optional[Tensor] = None,
        ssl: Optional[Tensor] = None,
        dialogue_context: Optional[Tensor] = None,
    ) -> Tensor:
        if x_t.ndim != 3 or semantic.ndim != 3:
            raise ValueError("x_t and semantic must be [B, frames, 1024]")
        b, frames, _ = x_t.shape
        if semantic.shape[:2] != (b, frames):
            raise ValueError("semantic must have the same batch/frame shape as x_t")
        if prosody is None:
            prosody = x_t.new_zeros((b, frames, self.cfg.prosody_dim))
        if speaker is None:
            speaker = x_t.new_zeros((b, frames, self.cfg.speaker_dim))
        elif speaker.ndim == 2:
            speaker = speaker[:, None, :].expand(-1, frames, -1)
        if prosody.shape[:2] != (b, frames) or speaker.shape[:2] != (b, frames):
            raise ValueError("conditions must align to [B, frames, *]")

        h = self.input(x_t.transpose(1, 2))
        sem = semantic.transpose(1, 2)
        h = h + self.prosody_proj(prosody.transpose(1, 2))
        h = h + self.speaker_proj(speaker.transpose(1, 2))
        if self.rhythm_proj is not None:
            if rhythm is None:
                rhythm = x_t.new_zeros((b, frames, self.cfg.rhythm_dim))
            if rhythm.shape != (b, frames, self.cfg.rhythm_dim):
                raise ValueError(f"rhythm must be [B,frames,{self.cfg.rhythm_dim}]")
            h = h + self.rhythm_proj(rhythm.transpose(1, 2))
        elif rhythm is not None:
            raise ValueError("rhythm was supplied to a checkpoint without rhythm_dim")
        if self.phone_embedding is not None:
            if phone_ids is None:
                phone_ids = torch.zeros((b, frames), dtype=torch.long, device=x_t.device)
            if phone_ids.shape != (b, frames):
                raise ValueError("phone_ids must be [B,frames]")
            if phone_ids.min().item() < 0 or phone_ids.max().item() >= self.cfg.phone_vocab_size:
                raise ValueError("phone id is outside the checkpoint vocabulary")
            if word_position is None:
                word_position = x_t.new_zeros((b, frames))
            if word_boundary is None:
                word_boundary = x_t.new_zeros((b, frames))
            if word_position.shape != (b, frames) or word_boundary.shape != (b, frames):
                raise ValueError("word_position and word_boundary must be [B,frames]")
            h = h + self.phone_embedding(phone_ids.long()).transpose(1, 2)
            structure = torch.stack([word_position, word_boundary], dim=1)
            h = h + self.structure_proj(structure)
        elif phone_ids is not None or word_position is not None or word_boundary is not None:
            raise ValueError("linguistic alignment was supplied to a checkpoint without phone vocabulary")
        if self.ssl_proj is not None:
            if ssl is None:
                ssl = x_t.new_zeros((b, frames, self.cfg.ssl_dim))
            if ssl.shape != (b, frames, self.cfg.ssl_dim):
                raise ValueError(f"ssl must be [B,frames,{self.cfg.ssl_dim}]")
            h = h + self.ssl_proj(ssl.transpose(1, 2))
        elif ssl is not None:
            raise ValueError("SSL features were supplied to a checkpoint without ssl_dim")
        if self.dialogue_context_proj is not None:
            if dialogue_context is None:
                dialogue_context = x_t.new_zeros((b, frames, self.cfg.dialogue_context_dim))
            if dialogue_context.shape != (b, frames, self.cfg.dialogue_context_dim):
                raise ValueError(
                    f"dialogue_context must be [B,frames,{self.cfg.dialogue_context_dim}]"
                )
            h = h + self.dialogue_context_proj(dialogue_context.transpose(1, 2))
        elif dialogue_context is not None:
            raise ValueError("dialogue context was supplied to a checkpoint without dialogue_context_dim")
        t_emb = self.time_mlp(_timestep_embedding(timestep, self.cfg.channels))
        skips = []
        for block in self.blocks:
            h, skip = block(h, t_emb, sem)
            skips.append(skip)
        h = torch.stack(skips, dim=0).sum(dim=0) / (len(skips) ** 0.5)
        return self.output(h).transpose(1, 2)

    def condition_dropout(self, prosody: Tensor, speaker: Tensor,
                          rhythm: Optional[Tensor] = None):
        """Apply the paper's 50/30/20 training condition schedule per sample."""
        if prosody.shape[0] != speaker.shape[0]:
            raise ValueError("prosody and speaker batches must match")
        probabilities = (
            self.cfg.cond_drop_all,
            self.cfg.cond_drop_prosody,
            self.cfg.cond_drop_prosody_and_speaker,
        )
        if any(p < 0 for p in probabilities) or abs(sum(probabilities) - 1.0) > 1e-6:
            raise ValueError("condition-drop probabilities must be non-negative and sum to 1")
        b = prosody.shape[0]
        r = torch.rand(b, device=prosody.device)
        # [0,.5): both conditions; [.5,.8): speaker only; [.8,1): neither.
        first = self.cfg.cond_drop_all
        second = first + self.cfg.cond_drop_prosody
        drop_prosody = r >= first
        drop_speaker = r >= second
        # The two masks are intentionally not independent: no speaker-only drop.
        p = prosody.clone()
        s = speaker.clone()
        p[drop_prosody] = 0
        s[drop_speaker] = 0
        if rhythm is None:
            return p, s
        if rhythm.shape[0] != prosody.shape[0]:
            raise ValueError("rhythm and prosody batches must match")
        rh = rhythm.clone()
        rh[drop_prosody] = 0
        # During the 50% fully conditional bucket, sample all four local/rhythm
        # combinations. This exposes the model to the independently guided
        # phone-internal and cross-word rhythm conditions used at inference.
        full_bucket = ~drop_prosody
        branch = torch.rand(b, device=prosody.device)
        p[full_bucket & (branch >= 0.50) & (branch < 0.75)] = 0
        rh[full_bucket & (branch >= 0.25) & (branch < 0.50)] = 0
        p[full_bucket & (branch >= 0.75)] = 0
        rh[full_bucket & (branch >= 0.75)] = 0
        return p, s, rh
