"""PCM16 WAV I/O and the paper's 24 kHz STFT/iSTFT transform."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from torch import Tensor, nn

from .config import ModelConfig


def read_pcm16_mono(path: str | Path, expected_sample_rate: int = 24_000) -> Tensor:
    """Read a contract-compliant WAV and return float32 samples in [-1, 1]."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    try:
        sample_rate, samples = wavfile.read(path)
    except Exception as exc:
        raise ValueError(f"Cannot read WAV file {path}: {exc}") from exc
    if sample_rate != expected_sample_rate:
        raise ValueError(f"Expected {expected_sample_rate} Hz, got {sample_rate} Hz")
    if samples.ndim != 1:
        raise ValueError(f"Expected mono PCM16 WAV, got shape {samples.shape}")
    if samples.dtype != np.int16:
        raise ValueError(f"Expected PCM16 WAV, got dtype {samples.dtype}")
    if samples.size == 0:
        raise ValueError("Audio is empty")
    return torch.from_numpy(samples.astype(np.float32) / 32768.0)


def write_pcm16_mono(path: str | Path, waveform: Tensor, sample_rate: int = 24_000) -> Path:
    """Write mono PCM16 without changing the number of samples."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = waveform.detach().cpu().numpy().astype(np.float32)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("waveform must be a non-empty one-dimensional tensor")
    if not np.isfinite(samples).all():
        raise ValueError("waveform contains non-finite values")
    pcm = np.rint(np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    wavfile.write(path, sample_rate, pcm)
    return path


class SpectrogramTransform(nn.Module):
    """STFT using time-first log magnitudes internally.

    Public shapes:
      waveform: [B, L]
      magnitude: [B, T, F] (log1p of linear magnitude)
      phase: [B, F, T]
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.register_buffer(
            "window", torch.hann_window(config.win_length), persistent=False
        )

    def complex_stft(self, waveform: Tensor) -> Tensor:
        if waveform.ndim != 2:
            raise ValueError("waveform must have shape [batch, samples]")
        if waveform.shape[-1] < self.config.n_fft // 2:
            waveform = torch.nn.functional.pad(
                waveform, (0, self.config.n_fft // 2 - waveform.shape[-1])
            )
        return torch.stft(
            waveform,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )

    def forward(self, waveform: Tensor) -> tuple[Tensor, Tensor]:
        spectrum = self.complex_stft(waveform)
        linear_magnitude = spectrum.abs().transpose(1, 2)
        return torch.log1p(linear_magnitude), spectrum.angle()

    def linear_to_log(self, magnitude: Tensor) -> Tensor:
        return torch.log1p(magnitude.clamp_min(0.0))

    def log_to_linear(self, magnitude: Tensor) -> Tensor:
        return torch.expm1(magnitude).clamp_min(0.0)

    def inverse(self, log_magnitude: Tensor, phase: Tensor, length: int) -> Tensor:
        if log_magnitude.ndim != 3 or phase.ndim != 3:
            raise ValueError("magnitude and phase must be three-dimensional")
        linear = self.log_to_linear(log_magnitude).transpose(1, 2)
        complex_spectrum = torch.polar(linear, phase)
        return torch.istft(
            complex_spectrum,
            n_fft=self.config.n_fft,
            hop_length=self.config.hop_length,
            win_length=self.config.win_length,
            window=self.window,
            center=True,
            length=length,
        )
