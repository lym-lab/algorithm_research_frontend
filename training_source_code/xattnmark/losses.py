"""Loss functions for XAttnMark training.

- TFMaskingLoss: psychoacoustic-aligned time-frequency masking loss (paper Eq. 4-6).
- MultiScaleMelSpectrogramLoss: multi-scale linear + log mel loss.
- LossBalancer: gradient-norm balancing switched on at step 59k, with optional
  waveform-gradient norm probing.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
from torch import nn
from torch.nn import functional as F

try:
    import torchaudio
    from torchaudio.transforms import MelSpectrogram
except ImportError:  # pragma: no cover
    torchaudio = None
    MelSpectrogram = None


@torch.no_grad()
def cover_edges(transform: nn.Module) -> None:
    """Assign missing outer triangle mass to the nearest edge mel band."""
    fb = transform.mel_scale.fb  # [FFT bins, mel bands]
    gap = (1.0 - fb.sum(1)).clamp_min(0)
    gap[gap < 1e-5] = 0
    mid = len(gap) // 2
    fb[:mid, 0] += gap[:mid]
    fb[mid:, -1] += gap[mid:]


def _hz_to_mel(f: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + f / 700.0)


def _mel_to_hz(m: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def get_extra_padding_for_conv1d(x, kernel_size, stride, padding_total=0):
    length = x.shape[-1]
    n_frames = (length - kernel_size + padding_total) / stride + 1
    ideal_length = (math.ceil(n_frames) - 1) * stride + (kernel_size - padding_total)
    return ideal_length - length


def pad_for_conv1d(x, kernel_size, stride, padding_total=0):
    extra = get_extra_padding_for_conv1d(x, kernel_size, stride, padding_total)
    return F.pad(x, (0, extra))


class TFMaskingLoss(nn.Module):
    """Psychoacoustic-aligned TF masking L2 loss (paper Eq. 4-6)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 256,
        n_mels: int = 80,
        f_min: float = 0.0,
        f_max: Optional[float] = None,
        alpha_s: float = 0.8,
        forward_ms: float = 200.0,
        backward_ms: float = 20.0,
        base_radius: int = 3,
        freq_decay_up: float = 1.0,
        freq_decay_down: float = 2.0,
        time_decay_fwd: float = 1.0,
        time_decay_bwd: float = 2.0,
        adaptive_gamma: bool = True,
        eps: float = 1e-8,
        stft_normalized: bool = True,
        reduction: str = "sum",
        loss_scale: float = 1.0,
        cover_mel_edges: bool = False,
    ):
        super().__init__()
        if MelSpectrogram is None:
            raise ImportError("torchaudio is required for TFMaskingLoss")
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.alpha_s = alpha_s
        self.freq_decay_up = freq_decay_up
        self.freq_decay_down = freq_decay_down
        self.time_decay_fwd = time_decay_fwd
        self.time_decay_bwd = time_decay_bwd
        self.adaptive_gamma = adaptive_gamma
        self.eps = eps
        self.stft_normalized = stft_normalized
        self.reduction = reduction
        self.loss_scale = loss_scale
        fmax = f_max if f_max is not None else sample_rate / 2

        self.mel = MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=fmax,
            power=1.0,
            normalized=stft_normalized,
        )
        n_freqs = n_fft // 2 + 1
        fb = torchaudio.functional.melscale_fbanks(
            n_freqs=n_freqs,
            f_min=f_min,
            f_max=fmax,
            n_mels=n_mels,
            sample_rate=sample_rate,
            norm=None,
            mel_scale="htk",
        ).T
        if cover_mel_edges:
            if f_min != 0 or fmax != sample_rate / 2:
                raise ValueError("Edge coverage requires a full-band transform")
            cover_edges(self.mel)
            fb = self.mel.mel_scale.fb.T

        freqs = torch.linspace(0, sample_rate / 2, n_freqs)
        centers = (fb * freqs.unsqueeze(0)).sum(dim=1) / fb.sum(dim=1).clamp_min(1e-12)
        center_hz = _mel_to_hz(_hz_to_mel(centers))
        W = 25.0 + 75.0 * (1.0 + 1.4 * (center_hz / 1000.0) ** 2) ** 0.69
        spacing = torch.abs(torch.diff(center_hz))
        spacing = torch.cat([spacing, spacing[-1:]]).clamp_min(1e-6)
        gamma = W / spacing[0].clamp_min(1e-6)
        radius = base_radius * gamma if adaptive_gamma else torch.full_like(gamma, float(base_radius))
        self.register_buffer("radius", radius)

        hop_s = hop_length / sample_rate
        self.r_b = max(1, int(math.ceil(backward_ms / 1000.0 / hop_s)))
        self.r_f = max(1, int(math.ceil(forward_ms / 1000.0 / hop_s)))

        bins = torch.arange(n_mels)
        dm = bins[:, None] - bins
        freq = freq_decay_up * dm.clamp_min(0) + freq_decay_down * dm.clamp_max(0)
        costs = []
        for dt in range(-self.r_b, self.r_f + 1):
            temporal = time_decay_fwd * max(dt, 0) + time_decay_bwd * min(dt, 0)
            decay = (freq + temporal).abs()
            costs.append(decay.float().masked_fill(dm.abs() > radius, float("inf")))
        self.register_buffer("costs", torch.stack(costs), persistent=False)

    def forward(self, x_wm: torch.Tensor, x_orig: torch.Tensor) -> torch.Tensor:
        """x_wm, x_orig: [B, 1, T] or [B, T]."""
        if x_wm.dim() == 2:
            x_wm = x_wm.unsqueeze(1)
        if x_orig.dim() == 2:
            x_orig = x_orig.unsqueeze(1)
        S_w = self.mel(x_wm)[:, 0]
        S_o = self.mel(x_orig)[:, 0]
        M, T = S_o.shape[-2], S_o.shape[-1]
        eps = self.eps
        log_o = 20.0 * torch.log10(S_o.clamp_min(eps))
        masker_max = S_o.max(dim=-1, keepdim=True).values
        masker = S_o > (self.alpha_s * masker_max)
        energy = torch.where(masker, log_o, torch.full_like(log_o, -1e4))

        E_star = torch.full_like(energy, -1e4)
        for dt, cost in enumerate(self.costs.unbind(), start=-self.r_b):
            if abs(dt) >= T:
                continue
            src = energy[..., max(0, -dt) : T - max(0, dt)]
            dst = E_star[..., max(0, dt) : T - max(0, -dt)]
            candidate = (src[:, None] - cost[..., None]).amax(dim=2)
            dst.copy_(torch.maximum(dst, candidate))

        log_w = 20.0 * torch.log10(S_w.clamp_min(eps))
        maskee = E_star > log_w
        E_safe = E_star.clamp(min=-120.0, max=120.0)
        lam = (1.0 + maskee.to(S_o.dtype) * torch.pow(10.0, E_safe / 20.0)).detach()
        with torch.no_grad():
            self.last_maskee_fraction = maskee.float().mean().detach()
            self.last_mean_lambda = lam.mean().detach()
        per_sample = (((S_w - S_o) ** 2) / lam).sum(dim=(-2, -1))
        if self.reduction == "mean":
            per_sample = per_sample / float(M * T)
        return per_sample.mean() * self.loss_scale


class MelSpectrogramWrapper(nn.Module):
    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: Optional[int] = None,
        n_mels: int = 64,
        sample_rate: int = 16000,
        f_min: float = 0.0,
        f_max: Optional[float] = None,
        normalized: bool = False,
    ):
        super().__init__()
        if MelSpectrogram is None:
            raise ImportError("torchaudio is required")
        self.n_fft = n_fft
        self.hop_length = int(hop_length)
        self.mel_transform = MelSpectrogram(
            n_mels=n_mels,
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=self.hop_length,
            win_length=win_length,
            f_min=f_min,
            f_max=f_max,
            normalized=normalized,
            window_fn=torch.hann_window,
            center=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = int((self.n_fft - self.hop_length) // 2)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = F.pad(x, (p, p), "reflect")
        x = pad_for_conv1d(x, self.n_fft, self.hop_length)
        mel = self.mel_transform(x)
        B, C, freqs, frames = mel.shape
        return mel.reshape(B, C * freqs, frames)


class MultiScaleMelSpectrogramLoss(nn.Module):
    def __init__(
        self,
        sample_rate: int = 16000,
        range_start: int = 6,
        range_end: int = 11,
        n_mels: int = 64,
        f_min: float = 0.0,
        f_max: Optional[float] = None,
        normalized: bool = True,
        alphas: bool = True,
        floor_level: float = 1e-5,
        cover_mel_edges: bool = False,
    ):
        super().__init__()
        self.mels = nn.ModuleList()
        self.alphas = []
        self.total = 0.0
        self.normalized = normalized
        self.floor_level = floor_level
        for i in range(range_start, range_end + 1):
            n_fft = 2 ** i
            hop = n_fft // 4
            self.mels.append(
                MelSpectrogramWrapper(
                    n_fft=n_fft,
                    hop_length=hop,
                    win_length=n_fft,
                    n_mels=n_mels,
                    sample_rate=sample_rate,
                    f_min=f_min,
                    f_max=f_max,
                    normalized=normalized,
                )
            )
            alpha = float(math.sqrt(n_fft - 1)) if alphas else 1.0
            self.alphas.append(alpha)
            self.total += alpha
        if cover_mel_edges:
            if f_min != 0 or f_max not in (None, sample_rate / 2):
                raise ValueError("Edge coverage requires a full-band transform")
            for wrapper in self.mels:
                cover_edges(wrapper.mel_transform)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss = x.new_zeros(())
        for alpha, mel in zip(self.alphas, self.mels):
            s_x = mel(x)
            s_y = mel(y)
            log_x = torch.log10(self.floor_level + s_x)
            log_y = torch.log10(self.floor_level + s_y)
            loss = loss + alpha * (F.l1_loss(s_x, s_y) + F.mse_loss(log_x, log_y))
        if self.normalized:
            loss = loss / self.total
        return loss


class LossBalancer:
    """Balance quality losses by normalizing their gradient norms w.r.t. waveform."""

    def __init__(
        self,
        weights: Dict[str, float],
        balance_grads: bool = True,
        total_norm: float = 1.0,
        ema_decay: float = 0.999,
        per_batch_item: bool = True,
        epsilon: float = 1e-12,
        monitor: bool = True,
    ):
        self.weights = weights
        self.balance_grads = balance_grads
        self.total_norm = total_norm or 1.0
        self.ema_decay = ema_decay
        self.per_batch_item = per_batch_item
        self.epsilon = epsilon
        self.monitor = monitor
        self.probe = False
        self.ema: Dict[str, float] = {}
        self.metrics: Dict[str, float] = {}
        self.scales: Dict[str, float] = {}
        self.instant: Dict[str, float] = {}

    def backward(self, losses: Dict[str, torch.Tensor], input_tensor: torch.Tensor) -> torch.Tensor:
        self.instant = {}
        if self.probe:
            for k, v in losses.items():
                (g,) = torch.autograd.grad(v, input_tensor, retain_graph=True)
                self.instant["wave_norm_" + k] = float(g.flatten(1).norm(dim=1).mean())

        losses = {
            k: v for k, v in losses.items() if self.weights.get(k, 0.0) > 0.0 and v.requires_grad
        }
        if not losses:
            return input_tensor.new_zeros(())

        norms: Dict[str, torch.Tensor] = {}
        grads: Dict[str, torch.Tensor] = {}
        for name, loss in losses.items():
            (grad,) = torch.autograd.grad(loss, [input_tensor], retain_graph=True, allow_unused=True)
            if grad is None:
                continue
            grads[name] = grad
            if self.per_batch_item and grad.dim() > 1:
                dims = tuple(range(1, grad.dim()))
                norm = grad.norm(dim=dims, p=2).mean()
            else:
                norm = grad.norm(p=2)
            norms[name] = norm

        if not norms:
            return input_tensor.new_zeros(())

        avg_norms: Dict[str, torch.Tensor] = {}
        for name, n in zip(norms, torch.stack(list(norms.values())).detach().tolist()):
            if name not in self.ema:
                self.ema[name] = n
            else:
                self.ema[name] = self.ema_decay * self.ema[name] + (1.0 - self.ema_decay) * n
            avg_norms[name] = torch.tensor(
                self.ema[name], device=input_tensor.device, dtype=input_tensor.dtype
            )

        total_weights = sum(self.weights.get(k, 1.0) for k in norms)
        desired = {k: self.weights.get(k, 1.0) / total_weights for k in norms}

        out_grad = torch.zeros_like(input_tensor)
        effective_loss = input_tensor.new_zeros(())
        self.scales = {}
        for name, avg_norm in avg_norms.items():
            if self.balance_grads:
                scale = desired[name] * self.total_norm / (self.epsilon + avg_norm)
            else:
                scale = self.weights.get(name, 1.0)
            self.scales[name] = float(scale)
            out_grad = out_grad + grads[name] * scale
            effective_loss = effective_loss + scale * losses[name].detach()
        input_tensor.backward(out_grad)

        if self.monitor:
            total = sum(self.ema[k] for k in norms) + 1e-12
            self.metrics = {f"ratio_{k}": float(v) / total for k, v in avg_norms.items()}
        return effective_loss
