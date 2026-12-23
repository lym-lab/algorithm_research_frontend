from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import STFTConfig


class STFT(nn.Module):
    '''Complex [batch, frequency, time]; preserve length explicitly on synthesis.'''

    def __init__(self, config: STFTConfig = STFTConfig()) -> None:
        super().__init__()
        self.config = config
        self.register_buffer('window', torch.hann_window(config.win_length), persistent=False)

    def forward(self, audio: Tensor) -> Tensor:
        cfg = self.config
        with torch.autocast(audio.device.type, enabled=False):
            return torch.stft(audio.float(), cfg.n_fft, cfg.hop_length, cfg.win_length,
                              self.window.float(), pad_mode='constant', return_complex=True)

    def inverse(self, spectrum: Tensor, length: int) -> Tensor:
        cfg = self.config
        with torch.autocast(spectrum.device.type, enabled=False):
            return torch.istft(spectrum.to(torch.complex64), cfg.n_fft, cfg.hop_length,
                               cfg.win_length, self.window.float(), length=length)


def normalize_energy(audio: Tensor, dbfs: float = -24.0) -> Tensor:
    with torch.autocast(audio.device.type, enabled=False):
        audio = audio.float()
        rms = audio.square().mean(-1, keepdim=True).clamp_min(1e-16).sqrt()
        return audio * (10 ** (dbfs / 20) / rms)


def phase_shift(audio: Tensor, radians: Tensor | float | None = None) -> Tensor:
    '''Constant phase per example, random in [-pi, pi] unless specified.'''
    with torch.autocast(audio.device.type, enabled=False):
        if radians is None:
            radians = torch.empty(audio.shape[:-1], device=audio.device).uniform_(-math.pi, math.pi)
        phase = torch.as_tensor(radians, device=audio.device, dtype=torch.float32).unsqueeze(-1)
        spectrum = torch.fft.rfft(audio.float()) * torch.polar(torch.ones_like(phase), phase)
        return torch.fft.irfft(spectrum, n=audio.size(-1))


def resample(audio: Tensor, source_rate: int, target_rate: int = 48000) -> Tensor:
    '''Band-limit before downsampling. Supports arbitrary leading dimensions.'''
    if min(source_rate, target_rate, audio.size(-1)) <= 0:
        raise ValueError('Rates and signal length must be positive')
    with torch.autocast(audio.device.type, enabled=False):
        audio = audio.float()
        if source_rate == target_rate:
            return audio
        length = audio.size(-1)
        size = max(1, round(length * target_rate / source_rate))
        if target_rate < source_rate:
            bins = torch.fft.rfftfreq(length, device=audio.device)
            spectrum = torch.fft.rfft(audio) * (bins <= 0.5 * target_rate / source_rate)
            audio = torch.fft.irfft(spectrum, n=length)
        output = F.interpolate(audio.reshape(-1, 1, length), size, mode='linear', align_corners=False)
        return output.reshape(*audio.shape[:-1], size)
