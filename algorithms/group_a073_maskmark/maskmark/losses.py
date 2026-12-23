from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    from torch.amp import GradScaler
except ImportError:  # Older PyTorch 2.x exposes only the CUDA-specific scaler.
    from torch.cuda.amp import GradScaler

from .config import STFTConfig
from .stft import STFT


class MultiResolutionSTFTLoss(nn.Module):
    '''Mean spectral convergence plus log-magnitude L1 at three resolutions.'''

    def __init__(self, resolutions: tuple[tuple[int, int, int], ...] = (
            (512, 50, 240), (1024, 120, 600), (2048, 240, 1200))) -> None:
        super().__init__()
        self.transforms = nn.ModuleList(
            STFT(STFTConfig(n_fft=size, hop_length=hop, win_length=window))
            for size, hop, window in resolutions
        )

    def forward(self, marked: Tensor, clean: Tensor) -> Tensor:
        with torch.autocast(marked.device.type, enabled=False):
            losses = []
            for transform in self.transforms:
                prediction = transform(marked).abs().clamp_min(1e-5)
                target = transform(clean).abs().clamp_min(1e-5)
                error = (prediction - target).flatten(1).norm(dim=1)
                relative = error / target.flatten(1).norm(dim=1).clamp_min(1e-7)
                losses.append(relative.mean() + F.l1_loss(prediction.log(), target.log()))
            return torch.stack(losses).mean()


class GradientBalancer:
    '''Optional ablation: EnCodec-style waveform balancing with instantaneous per-example norms.

    Use a detached leaf for the channel input. One scaled BCE backward computes
    detector gradients and the channel VJP. Only the balanced VJP reaches the
    embedder. Instantaneous rather than EMA norms enforce the ratio each step.
    '''

    def __init__(self, spec_ratio: float = 100.0) -> None:
        if spec_ratio <= 0:
            raise ValueError('spec_ratio must be positive')
        self.ratio = spec_ratio

    def combine(self, spec_grad: Tensor, bce_grad: Tensor) -> Tensor:
        spec = F.normalize(spec_grad.float(), dim=-1)
        bits = F.normalize(bce_grad.float(), dim=-1)
        return (self.ratio * spec + bits) / (self.ratio + 1)

    def backward(self, marked: Tensor, proxy: Tensor, spec: Tensor, bce: Tensor,
                 scaler: GradScaler, accumulation: int = 1) -> None:
        scaler.scale(bce / accumulation).backward()
        if proxy.grad is None:
            raise RuntimeError('BCE is disconnected from the waveform proxy')
        spec_grad, = torch.autograd.grad(spec, marked)
        direction = self.combine(spec_grad, proxy.grad)
        marked.backward(scaler.scale(direction / (len(marked) * accumulation)))


class AutoClip:
    '''Clip unscaled parameter gradients using the running norm percentile.'''

    def __init__(self, percentile: float = 10.0) -> None:
        if not 0 <= percentile <= 100:
            raise ValueError('Percentile must be between 0 and 100')
        self.percentile = percentile
        self.history: list[float] = []

    @torch.no_grad()
    def __call__(self, parameters: Iterable[nn.Parameter]) -> float:
        params = [param for param in parameters if param.grad is not None]
        if not params:
            raise RuntimeError('No gradients to clip')
        norm = torch.stack([param.grad.norm() for param in params]).norm()
        if not torch.isfinite(norm):
            return float('nan')
        self.history.append(norm.item())
        threshold = torch.tensor(self.history).quantile(self.percentile / 100).item()
        nn.utils.clip_grad_norm_(params, threshold)
        return threshold
