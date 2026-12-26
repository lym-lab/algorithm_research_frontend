"""
Core Implementation of:
"Recoverable Audio Adversarial Examples for Voice Protection in One-shot Voice Conversion"
(Chenshuai Shu, Tianpeng Zheng, Yanxiang Chen, APSIPA ASC 2025)

Implements all 3 approaches (End-to-end, Embedding, Feedback) for both:
  - Attack process (Eqs. 4, 6, 8): x -> x + delta
  - Recovery process (Eqs. 5, 7, 9): (x + delta) -> (x + delta - delta')

Plus optional Bonus Improvements:
  - EoT (Expectation over Transformation) & frequency-band mask for compression robustness
  - Bounded energy regularization in recovery to prevent over-recovery distortion
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

ApproachType = Literal["e2e", "emb", "fb"]


@dataclass
class OptimizationResult:
    output_mel: Tensor
    perturbation: Tensor
    loss_history: List[float] = field(default_factory=list)
    sim_orig_history: List[float] = field(default_factory=list)
    sim_tgt_history: List[float] = field(default_factory=list)


def _build_band_mask(
    n_mels: int,
    device: torch.device,
    low_frac: float = 0.04,
    high_frac: float = 0.62,
    outside_weight: float = 0.1,
    energy_compensate: bool = True,
) -> Tensor:
    """Proportional frequency-band weighting mask focusing perturbations on speech formant bands
    (~200-3500 Hz for 24 kHz audio), which survive MP3/Opus psychoacoustic quantization and 8 kHz resampling.
    When energy_compensate=True, scales the mask to preserve total L2 perturbation budget."""
    mask = torch.full((1, n_mels, 1), outside_weight, device=device)
    low = max(0, int(round(n_mels * low_frac)))
    high = max(low + 1, min(n_mels, int(round(n_mels * high_frac))))
    mask[:, low:high, :] = 1.0
    if energy_compensate:
        rms = torch.sqrt(mask.pow(2).mean().clamp_min(1e-6))
        mask = mask / rms
    return mask


def _apply_eot_transform(mel: Tensor, noise_std: float = 0.08) -> Tensor:
    """Differentiable EoT surrogate simulating lossy codec / resampling distortion:
    additive noise + temporal smoothing + random high-frequency low-pass roll-off."""
    noisy = mel + torch.randn_like(mel) * noise_std
    # Random mild temporal smoothing
    if torch.rand(1).item() < 0.6:
        kernel = torch.tensor([0.2, 0.6, 0.2], device=mel.device, dtype=mel.dtype).view(1, 1, 3)
        C = mel.shape[1]
        noisy = F.conv1d(F.pad(noisy, (1, 1), mode="reflect"), kernel.expand(C, 1, 3), groups=C)
    # Random high-frequency roll-off simulating 3.5-4kHz lowpass / 8kHz resampling / MP3 cutoff
    if torch.rand(1).item() < 0.7:
        C = mel.shape[1]
        cutoff = int(torch.randint(low=int(C * 0.55), high=int(C * 0.78), size=(1,)).item())
        atten = torch.ones((1, C, 1), device=mel.device, dtype=mel.dtype)
        atten[:, cutoff:, :] = float(torch.empty(1).uniform_(0.1, 0.5).item())
        noisy = noisy * atten
    return noisy


def _cos_sim(a: Tensor, b: Tensor) -> float:
    return float(F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1).mean().item())


def run_attack(
    model: nn.Module,
    x_mel: Tensor,
    y_mel: Tensor,
    u_mel: Optional[Tensor] = None,
    approach: ApproachType = "emb",
    eps: float = 0.1,
    lam: float = 0.5,
    lr: float = 0.001,
    n_iters: int = 1500,
    seed: Optional[int] = 42,
    log_interval: int = 50,
    robust_eot: bool = False,
    band_aware: bool = False,
) -> OptimizationResult:
    """Generate adversarial perturbation delta so that x + delta hides x's speaker identity."""
    if approach in ("e2e", "fb") and u_mel is None:
        raise ValueError(f"Content mel u_mel is required for approach='{approach}'")

    device = x_mel.device
    if seed is not None:
        g = torch.Generator(device=device).manual_seed(seed)
        ptb = torch.zeros_like(x_mel).normal_(0.0, 1.0, generator=g).requires_grad_(True)
    else:
        ptb = torch.zeros_like(x_mel).normal_(0.0, 1.0).requires_grad_(True)

    opt = torch.optim.Adam([ptb], lr=lr)
    criterion = nn.MSELoss()
    band_mask = _build_band_mask(x_mel.shape[1], device) if band_aware else None

    with torch.no_grad():
        x_spk_emb = model.speaker_encoder(x_mel)
        y_spk_emb = model.speaker_encoder(y_mel)
        if approach == "e2e":
            org_out = model.inference(u_mel, x_mel)
            tgt_out = model.inference(u_mel, y_mel)
        elif approach == "fb":
            org_fb_emb = model.speaker_encoder(model.inference(u_mel, x_mel))

    loss_hist: List[float] = []
    sim_orig_hist: List[float] = []
    sim_tgt_hist: List[float] = []

    for step in range(n_iters):
        delta = eps * ptb.tanh()
        if band_mask is not None:
            delta = delta * band_mask
        adv_inp = x_mel + delta
        eval_inp = _apply_eot_transform(adv_inp) if robust_eot else adv_inp

        if approach == "e2e":
            # Eq. (4): L(F(x+delta, u), F(y, u)) - lam * L(F(x+delta, u), F(x, u))
            adv_out = model.inference(u_mel, eval_inp)
            loss = criterion(adv_out, tgt_out) - lam * criterion(adv_out, org_out)
        elif approach == "emb":
            # Eq. (6): L(Es(x+delta), Es(y)) - lam * L(Es(x+delta), Es(x))
            adv_emb = model.speaker_encoder(eval_inp)
            loss = criterion(adv_emb, y_spk_emb) - lam * criterion(adv_emb, x_spk_emb)
        elif approach == "fb":
            # Eq. (8): L(Es(F(x+delta, u)), Es(y)) - lam * L(Es(F(x+delta, u)), Es(x))
            adv_fb_emb = model.speaker_encoder(model.inference(u_mel, eval_inp))
            loss = criterion(adv_fb_emb, y_spk_emb) - lam * criterion(adv_fb_emb, x_spk_emb)
        else:
            raise ValueError(f"Unknown approach: {approach}")

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % log_interval == 0 or step == n_iters - 1:
            with torch.no_grad():
                cur_emb = model.speaker_encoder(adv_inp)
                loss_hist.append(float(loss.item()))
                sim_orig_hist.append(_cos_sim(cur_emb, x_spk_emb))
                sim_tgt_hist.append(_cos_sim(cur_emb, y_spk_emb))

    with torch.no_grad():
        final_delta = eps * ptb.tanh()
        if band_mask is not None:
            final_delta = final_delta * band_mask
        final_adv = x_mel + final_delta

    return OptimizationResult(
        output_mel=final_adv.detach(),
        perturbation=final_delta.detach(),
        loss_history=loss_hist,
        sim_orig_history=sim_orig_hist,
        sim_tgt_history=sim_tgt_hist,
    )


def run_recovery(
    model: nn.Module,
    adv_mel: Tensor,
    y_mel: Tensor,
    u_mel: Optional[Tensor] = None,
    x_mel_ref: Optional[Tensor] = None,
    approach: ApproachType = "emb",
    eps: float = 0.1,
    lam: float = 0.5,
    lr: float = 0.001,
    n_iters: int = 1500,
    seed: Optional[int] = 123,
    log_interval: int = 50,
    robust_eot: bool = False,
    band_aware: bool = False,
    reg_weight: float = 0.0,
) -> OptimizationResult:
    """Generate recovery perturbation delta' so that (adv_mel - delta') moves away from y
    and restores original speaker characteristics (Eqs. 5, 7, 9).

    Note: x_mel_ref is NEVER used in the loss; it is only used for optional monitoring logs.
    """
    if approach in ("e2e", "fb") and u_mel is None:
        raise ValueError(f"Content mel u_mel is required for approach='{approach}'")

    device = adv_mel.device
    if seed is not None:
        g = torch.Generator(device=device).manual_seed(seed)
        ptb_r = torch.zeros_like(adv_mel).normal_(0.0, 1.0, generator=g).requires_grad_(True)
    else:
        ptb_r = torch.zeros_like(adv_mel).normal_(0.0, 1.0).requires_grad_(True)

    opt = torch.optim.Adam([ptb_r], lr=lr)
    criterion = nn.MSELoss()
    band_mask = _build_band_mask(adv_mel.shape[1], device) if band_aware else None

    with torch.no_grad():
        y_spk_emb = model.speaker_encoder(y_mel)
        x_spk_emb = model.speaker_encoder(x_mel_ref) if x_mel_ref is not None else None
        if approach == "e2e":
            tgt_out = model.inference(u_mel, y_mel)
        elif approach == "fb":
            # Eq. (9): Es(F(y, u))
            tgt_fb_emb = model.speaker_encoder(model.inference(u_mel, y_mel))

    loss_hist: List[float] = []
    sim_orig_hist: List[float] = []
    sim_tgt_hist: List[float] = []

    for step in range(n_iters):
        delta_r = eps * ptb_r.tanh()
        if band_mask is not None:
            delta_r = delta_r * band_mask
        rec_inp = adv_mel - delta_r
        eval_inp = _apply_eot_transform(rec_inp, noise_std=0.03) if robust_eot else rec_inp

        if approach == "e2e":
            # Eq. (5): -lam * L(F(x+delta-delta', u), F(y, u))
            rec_out = model.inference(u_mel, eval_inp)
            loss = -lam * criterion(rec_out, tgt_out)
        elif approach == "emb":
            # Eq. (7): -lam * L(Es(x+delta-delta'), Es(y))
            rec_emb = model.speaker_encoder(eval_inp)
            loss = -lam * criterion(rec_emb, y_spk_emb)
        elif approach == "fb":
            # Eq. (9): -lam * L(Es(F(x+delta-delta', u)), Es(F(y, u)))
            rec_fb_emb = model.speaker_encoder(model.inference(u_mel, eval_inp))
            loss = -lam * criterion(rec_fb_emb, tgt_fb_emb)
        else:
            raise ValueError(f"Unknown approach: {approach}")

        if reg_weight > 0.0:
            loss = loss + reg_weight * delta_r.pow(2).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % log_interval == 0 or step == n_iters - 1:
            with torch.no_grad():
                cur_emb = model.speaker_encoder(rec_inp)
                loss_hist.append(float(loss.item()))
                sim_tgt_hist.append(_cos_sim(cur_emb, y_spk_emb))
                if x_spk_emb is not None:
                    sim_orig_hist.append(_cos_sim(cur_emb, x_spk_emb))

    with torch.no_grad():
        final_delta_r = eps * ptb_r.tanh()
        if band_mask is not None:
            final_delta_r = final_delta_r * band_mask
        final_rec = adv_mel - final_delta_r

    return OptimizationResult(
        output_mel=final_rec.detach(),
        perturbation=final_delta_r.detach(),
        loss_history=loss_hist,
        sim_orig_history=sim_orig_hist,
        sim_tgt_history=sim_tgt_hist,
    )
