from __future__ import annotations

import math
import subprocess
from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import STFTConfig, TransformsConfig
from .stft import STFT, phase_shift


def _resize(audio: Tensor, size: int) -> Tensor:
    return F.interpolate(audio[:, None], max(1, size), mode='linear', align_corners=False)[:, 0]


def _fit(audio: Tensor, length: int) -> Tensor:
    return F.pad(audio[..., :length], (0, max(0, length - audio.size(-1))))


def _uniform(bound: float) -> float:
    return torch.empty(()).uniform_(-bound, bound).item()


class DifferentiableChannelSimulation(nn.Module):
    '''Banks are [items,samples] mono tensors at the configured sample rate.'''

    names = ('lowpass', 'highpass', 'noise', 'dropout', 'reverb', 'pitch', 'speed', 'gate')

    def __init__(self, config: TransformsConfig = TransformsConfig(), stft: STFTConfig = STFTConfig(),
                 noise_bank: Tensor | None = None, rir_bank: Tensor | None = None) -> None:
        super().__init__()
        self.config = config
        self.rate = stft.sample_rate
        self.stft = STFT(stft)
        self.vocoder = STFT(replace(stft, hop_length=stft.win_length // 4))
        for name, bank in [('noise_bank', noise_bank), ('rir_bank', rir_bank)]:
            if bank is not None:
                if bank.ndim != 2 or not bank.numel() or not bank.abs().amax(-1).gt(0).all():
                    raise ValueError(f'Invalid {name}')
                bank = bank.detach().float()
            self.register_buffer(name, bank, persistent=False)

    def sample(self) -> list[str]:
        selected = torch.randperm(len(self.names))[:self.config.count].tolist()
        return [self.names[index] for index in selected if torch.rand(()).item() < self.config.probability]

    def forward(self, audio: Tensor, plan: list[str] | None = None) -> Tensor:
        audio = audio.float()
        for name in self.sample() if plan is None else plan:
            audio = self.transform(audio, name)
        return audio

    def _noise(self, audio: Tensor, cfg: TransformsConfig) -> Tensor:
        batch, length = audio.shape
        bank = self.noise_bank
        if bank is None:
            noise = torch.randn_like(audio)
        else:
            rows = torch.randint(len(bank), (batch, 1), device=audio.device)
            offsets = torch.randint(bank.size(1), (batch, 1), device=audio.device)
            noise = bank[rows, (offsets + torch.arange(length, device=audio.device)) % bank.size(1)]
        snr = audio.new_empty(batch, 1).uniform_(cfg.snr_min, cfg.snr_max)
        gain = audio.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return audio + noise * gain * 10 ** (-snr / 20)

    def _reverb(self, audio: Tensor) -> Tensor:
        batch, length = audio.shape
        if self.rir_bank is None:
            time = torch.arange(self.rate // 2, device=audio.device) / self.rate
            impulse = audio.new_empty(batch, len(time)).normal_() * torch.exp(-14 * time) * 0.015
            impulse[:, 0] = 1
        else:
            impulse = self.rir_bank[torch.randint(len(self.rir_bank), (batch,), device=audio.device)]
        impulse = F.normalize(impulse, dim=-1)
        size = 1 << (length + impulse.size(-1) - 2).bit_length()
        product = torch.fft.rfft(audio, size) * torch.fft.rfft(impulse, size)
        return torch.fft.irfft(product, size)[:, :length]

    def _stretch(self, audio: Tensor, factor: float) -> Tensor:
        '''Interpolate magnitudes and accumulate unwrapped phase increments.'''
        cfg = self.vocoder.config
        spectrum = self.vocoder(audio)
        length = max(1, round(audio.size(-1) * factor))
        steps = torch.arange(length // cfg.hop_length + 1, device=audio.device) / factor
        left = steps.long().clamp_max(spectrum.size(-1) - 1)
        right = (left + 1).clamp_max(spectrum.size(-1) - 1)
        magnitude = spectrum.abs()
        amplitude = torch.lerp(magnitude[..., left], magnitude[..., right], steps.frac())
        safe = torch.where(magnitude > 1e-6, spectrum, torch.ones_like(spectrum))
        phase = safe.angle()
        advance = torch.arange(phase.size(1), device=audio.device)[:, None] * (2 * math.pi * cfg.hop_length / cfg.n_fft)
        residual = phase[..., right] - phase[..., left] - advance
        increments = advance + residual - (2 * math.pi) * (residual / (2 * math.pi)).round()
        angles = torch.cat((phase[..., :1], increments[..., :-1]), -1).double().cumsum(-1)
        rotated = torch.polar(amplitude, angles.remainder(2 * math.pi).float())
        return self.vocoder.inverse(rotated, length)

    def transform(self, audio: Tensor, name: str, config: TransformsConfig | None = None) -> Tensor:
        cfg = config or self.config
        with torch.autocast(audio.device.type, enabled=False):
            audio = audio.float()
            length = audio.size(-1)
            if name in ('lowpass', 'highpass'):
                freq = torch.fft.rfftfreq(length, 1 / self.rate, device=audio.device)
                keep = freq <= cfg.lowpass if name == 'lowpass' else freq >= cfg.highpass
                return torch.fft.irfft(torch.fft.rfft(audio) * keep, n=length)
            if name == 'noise':
                return self._noise(audio, cfg)
            if name == 'dropout':
                return audio * (torch.rand_like(audio) >= cfg.dropout)
            if name == 'reverb':
                return self._reverb(audio)
            if name == 'pitch':
                return _resize(self._stretch(audio, 2 ** (_uniform(cfg.semitones) / 12)), length)
            if name == 'speed':
                return _fit(_resize(audio, round(length / (1 + _uniform(cfg.speed)))), length)
            if name == 'gate':
                spectrum = self.stft(audio)
                magnitude = spectrum.abs()
                threshold = magnitude.amax(1, keepdim=True) * 10 ** (cfg.gate_db / 20)
                gate = torch.sigmoid(6 * (magnitude / threshold.clamp_min(1e-7) - 1))
                return self.stft.inverse(spectrum * gate, length)
            raise ValueError(f'Unknown transform: {name}')


def _codec(audio: Tensor, name: str, rate: int) -> Tensor:
    import numpy as np

    codec = 'libmp3lame' if name == 'mp3' else 'libvorbis'
    base = ['ffmpeg', '-v', 'error', '-nostdin']
    pcm = ['-f', 'f32le', '-ar', str(rate), '-ac', '1']
    outputs = []
    for waveform in audio.cpu():
        encoded = subprocess.run(base + pcm + ['-i', '-', '-c:a', codec, '-b:a', '96k', '-f', name, '-'],
                                 input=waveform.numpy().astype('<f4').tobytes(), capture_output=True,
                                 timeout=60, check=True)
        decoded = subprocess.run(base + ['-i', '-'] + pcm + ['-'], input=encoded.stdout,
                                 capture_output=True, timeout=60, check=True)
        outputs.append(torch.from_numpy(np.frombuffer(decoded.stdout, '<f4').copy()))
    return _fit(nn.utils.rnn.pad_sequence(outputs, batch_first=True).to(audio.device), audio.size(-1))


class EvalTransformSuite(nn.Module):
    names = ('clean', *DifferentiableChannelSimulation.names, 'mulaw', 'compression',
             'phase', 'clip', 'eq', 'silence', 'stretch')
    optional = ('ogg', 'mp3')

    def __init__(self, channel: DifferentiableChannelSimulation | None = None) -> None:
        super().__init__()
        self.channel = channel or DifferentiableChannelSimulation()
        self.hard = replace(self.channel.config, lowpass=3000, highpass=800, snr_min=10, snr_max=10,
                            dropout=0.005, semitones=2, speed=0.1, gate_db=-25)

    @torch.no_grad()
    def forward(self, audio: Tensor, name: str) -> Tensor:
        '''Silence removal and stretching change length; evaluate single clips for exact durations.'''
        audio = audio.float()
        rate = self.channel.rate
        if name == 'clean':
            return audio
        if name in self.channel.names:
            return self.channel.transform(audio, name, self.hard)
        if name == 'mulaw':
            coded = audio.sign() * torch.log1p(255 * audio.abs().clamp_max(1)) / math.log(256)
            quantized = ((coded + 1) * 127.5).round() / 127.5 - 1
            return quantized.sign() * torch.expm1(quantized.abs() * math.log(256)) / 255
        if name == 'compression':
            width = 2 * (rate // 200) + 1
            level = F.avg_pool1d(audio.square()[:, None], width, 1, width // 2)[:, 0].sqrt()
            return audio * (level / 0.05).clamp_min(1).pow(-0.75)
        if name == 'phase':
            return phase_shift(audio)
        if name == 'clip':
            limit = audio.abs().quantile(0.95, dim=-1, keepdim=True)
            return audio.clamp(-limit, limit)
        if name == 'eq':
            freq = torch.fft.rfftfreq(audio.size(-1), 1 / rate, device=audio.device)
            bands = torch.bucketize(freq, audio.new_tensor([125, 500, 2000, 4000, 8000]))
            gains = 10 ** (audio.new_empty(len(audio), 6).uniform_(-1, 1) / 20)
            return torch.fft.irfft(torch.fft.rfft(audio) * gains[:, bands], n=audio.size(-1))
        if name == 'silence':
            width = rate // 50
            chunks = F.pad(audio, (0, -audio.size(-1) % width)).reshape(len(audio), -1, width)
            levels = chunks.square().mean(-1)
            keep = levels > levels.amax(-1, keepdim=True) * 1e-4
            clips = [row[mask].flatten() if mask.any() else row[0] for row, mask in zip(chunks, keep)]
            return nn.utils.rnn.pad_sequence(clips, batch_first=True)[:, :audio.size(-1)]
        if name == 'stretch':
            return self.channel._stretch(audio, 1.1 if torch.rand(()) < 0.5 else 0.9)
        if name in self.optional:
            return _codec(audio, name, rate)
        raise ValueError(f'Unknown evaluation transform: {name}')
