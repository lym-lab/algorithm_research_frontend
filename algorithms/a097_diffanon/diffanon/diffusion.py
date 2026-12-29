"""Forward/reverse diffusion utilities and DiffAnon CFG sampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import Tensor


@dataclass
class DiffusionSchedule:
    steps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02

    def __post_init__(self) -> None:
        betas = torch.linspace(self.beta_start, self.beta_end, self.steps, dtype=torch.float32)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        self.betas, self.alphas, self.alpha_bars = betas, alphas, abar

    def to(self, device: torch.device | str) -> "DiffusionSchedule":
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alpha_bars = self.alpha_bars.to(device)
        return self

    def q_sample(self, x0: Tensor, timestep: Tensor, noise: Optional[Tensor] = None) -> Tensor:
        noise = torch.randn_like(x0) if noise is None else noise
        a = self.alpha_bars.to(x0.device)[timestep].view(-1, 1, 1)
        return a.sqrt() * x0 + (1.0 - a).sqrt() * noise

    def ddim_step(self, x_t: Tensor, x0_hat: Tensor, timestep: int, next_timestep: int) -> Tensor:
        """Deterministic DDIM (eta=0) update for x0 prediction."""
        if next_timestep < 0:
            return x0_hat
        abar = self.alpha_bars.to(x_t.device)
        a_t = abar[timestep]
        a_next = abar[next_timestep]
        eps = (x_t - a_t.sqrt() * x0_hat) / (1.0 - a_t).sqrt().clamp_min(1e-8)
        return a_next.sqrt() * x0_hat + (1.0 - a_next).sqrt() * eps


def _model_call(
    model: Callable[..., Tensor],
    x: Tensor,
    t: Tensor,
    semantic: Tensor,
    prosody: Optional[Tensor],
    speaker: Optional[Tensor],
    **conditions: Optional[Tensor],
) -> Tensor:
    return model(x, t, semantic, prosody, speaker, **conditions)


@torch.no_grad()
def ddim_sample(
    model: Callable[..., Tensor],
    schedule: DiffusionSchedule,
    semantic: Tensor,
    prosody: Optional[Tensor] = None,
    speaker: Optional[Tensor] = None,
    *,
    steps: int = 100,
    prosody_guidance: Optional[float] = 1.0,
    speaker_guidance: Optional[float] = None,
    within_guidance: Optional[float] = None,
    rhythm_guidance: Optional[float] = None,
    rhythm: Optional[Tensor] = None,
    phone_ids: Optional[Tensor] = None,
    word_position: Optional[Tensor] = None,
    word_boundary: Optional[Tensor] = None,
    ssl: Optional[Tensor] = None,
    dialogue_context: Optional[Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Generate anonymized codec embeddings with the paper's CFG modes.

    ``prosody_guidance`` implements Eq. (4): base=(semantic,null,pseudo-speaker)
    and conditional=(semantic,source-prosody,pseudo-speaker).  Set it to
    ``None`` to disable prosody conditioning.  ``speaker_guidance`` implements
    Eq. (5) and is mutually exclusive with prosody guidance.
    """
    if semantic.ndim != 3:
        raise ValueError("semantic must be [B, frames, embedding_dim]")
    if steps <= 0:
        raise ValueError("steps must be positive")
    if speaker is None:
        raise ValueError("an anonymizing pseudo-speaker embedding is required")
    hierarchical_guidance = within_guidance is not None or rhythm_guidance is not None
    if ((prosody_guidance is not None and speaker_guidance is not None)
            or (hierarchical_guidance and speaker_guidance is not None)):
        raise ValueError("choose prosody_guidance or speaker_guidance, not both")
    device = semantic.device
    schedule.to(device)
    b = semantic.shape[0]
    x = torch.randn(semantic.shape, device=device, dtype=semantic.dtype, generator=generator)
    time_ids = torch.linspace(schedule.steps - 1, 0, steps, device=device).round().long()
    time_ids = torch.unique_consecutive(time_ids)
    null_prosody = None
    null_speaker = None
    structure = {"rhythm": rhythm, "phone_ids": phone_ids,
                 "word_position": word_position, "word_boundary": word_boundary,
                 "ssl": ssl, "dialogue_context": dialogue_context}
    for i, t_int in enumerate(time_ids.tolist()):
        t = torch.full((b,), t_int, device=device, dtype=torch.long)
        if speaker_guidance is not None:
            cond = _model_call(model, x, t, semantic, null_prosody, speaker, **structure)
            uncond = _model_call(model, x, t, semantic, null_prosody, null_speaker, **structure)
            x0_hat = (speaker_guidance + 1.0) * cond - speaker_guidance * uncond
        elif hierarchical_guidance:
            gw = 0.0 if within_guidance is None else float(within_guidance)
            gr = 0.0 if rhythm_guidance is None else float(rhythm_guidance)
            base = _model_call(model, x, t, semantic, None, speaker,
                               rhythm=None, **{k: v for k, v in structure.items() if k != "rhythm"})
            if gw == 0.0 and gr == 0.0:
                x0_hat = base
            elif gr == 0.0:
                within = _model_call(model, x, t, semantic, prosody, speaker,
                                     rhythm=None, **{k: v for k, v in structure.items() if k != "rhythm"})
                x0_hat = base + gw * (within - base)
            elif gw == 0.0:
                cross_word = _model_call(model, x, t, semantic, None, speaker,
                                         rhythm=rhythm,
                                         **{k: v for k, v in structure.items()
                                            if k not in {"rhythm"}})
                x0_hat = base + gr * (cross_word - base)
            else:
                within = _model_call(model, x, t, semantic, prosody, speaker,
                                     rhythm=None, **{k: v for k, v in structure.items() if k != "rhythm"})
                cross_word = _model_call(model, x, t, semantic, None, speaker,
                                         rhythm=rhythm,
                                         **{k: v for k, v in structure.items() if k != "rhythm"})
                both = _model_call(model, x, t, semantic, prosody, speaker, **structure)
                interaction = both - within - cross_word + base
                x0_hat = (base + gw * (within - base) + gr * (cross_word - base)
                          + gw * gr * interaction)
        else:
            base = _model_call(model, x, t, semantic, null_prosody, speaker, **structure)
            if prosody_guidance is None or prosody is None:
                x0_hat = base
            else:
                cond = _model_call(model, x, t, semantic, prosody, speaker, **structure)
                x0_hat = base + float(prosody_guidance) * (cond - base)
        next_t = int(time_ids[i + 1].item()) if i + 1 < len(time_ids) else -1
        x = schedule.ddim_step(x, x0_hat, t_int, next_t)
    return x


def diffusion_loss(model, schedule: DiffusionSchedule, x0: Tensor, semantic: Tensor,
                   prosody: Tensor, speaker: Tensor,
                   frame_mask: Optional[Tensor] = None,
                   rhythm: Optional[Tensor] = None,
                   phone_ids: Optional[Tensor] = None,
                   word_position: Optional[Tensor] = None,
                   word_boundary: Optional[Tensor] = None,
                   ssl: Optional[Tensor] = None,
                   dialogue_context: Optional[Tensor] = None) -> Tensor:
    """One paper-style x0-prediction training loss with scheduled CFG drops."""
    b = x0.shape[0]
    t = torch.randint(0, schedule.steps, (b,), device=x0.device)
    noise = torch.randn_like(x0)
    x_t = schedule.q_sample(x0, t, noise)
    # The model owns the exact 50/30/20 per-example schedule.
    dropped = model.condition_dropout(prosody, speaker, rhythm)
    if rhythm is None:
        p, s = dropped
        r = None
    else:
        p, s, r = dropped
    pred = model(x_t, t, semantic, p, s, rhythm=r, phone_ids=phone_ids,
                 word_position=word_position, word_boundary=word_boundary, ssl=ssl,
                 dialogue_context=dialogue_context)
    error = (pred - x0).pow(2)
    if frame_mask is not None:
        if frame_mask.shape != x0.shape[:2]:
            raise ValueError("frame_mask must be [batch, frames]")
        weights = frame_mask.to(error.dtype)[..., None]
        return (error * weights).sum() / weights.sum().clamp_min(1.0) / error.shape[-1]
    return error.mean()
