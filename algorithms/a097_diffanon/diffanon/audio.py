"""Dependency-light waveform I/O and acoustic feature extraction."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F


def load_wav(path: str | Path, sample_rate: int = 16_000) -> Tensor:
    """Load PCM WAV as mono float32 ``[samples]`` and optionally resample."""
    path = Path(path)
    if path.suffix.lower() != ".wav":
        try:
            import soundfile as sf
        except ImportError as exc:
            raise RuntimeError("FLAC/other formats require `pip install soundfile`") from exc
        x, src_rate = sf.read(path, always_2d=True, dtype="float32")
        x = x.mean(axis=1)
    else:
        with wave.open(str(path), "rb") as f:
            channels, width, src_rate, frames = (
                f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes()
            )
            raw = f.readframes(frames)
        dtypes = {1: np.uint8, 2: np.int16, 4: np.int32}
        if width not in dtypes:
            raise ValueError(f"unsupported PCM sample width: {width}")
        x = np.frombuffer(raw, dtype=dtypes[width]).astype(np.float32)
        if width == 1:
            x = (x - 128.0) / 128.0
        else:
            x /= float(2 ** (8 * width - 1))
        x = x.reshape(-1, channels).mean(axis=1)
    wav = torch.from_numpy(x)
    if src_rate != sample_rate:
        length = round(wav.numel() * sample_rate / src_rate)
        wav = F.interpolate(wav[None, None], size=length, mode="linear", align_corners=False)[0, 0]
    return wav.clamp(-1.0, 1.0)


def save_wav(path: str | Path, waveform: Tensor, sample_rate: int = 16_000) -> None:
    """Write mono waveform to 16-bit PCM WAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = waveform.detach().float().cpu().flatten().clamp(-1.0, 1.0)
    pcm = (x.numpy() * 32767.0).round().astype(np.int16)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(pcm.tobytes())


def _hz_to_mel(freq: Tensor) -> Tensor:
    return 2595.0 * torch.log10(1.0 + freq / 700.0)


def _mel_to_hz(mel: Tensor) -> Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int, f_min: float = 40.0,
                   f_max: float | None = None, device: torch.device | None = None) -> Tensor:
    f_max = float(sample_rate / 2 if f_max is None else f_max)
    bounds = _hz_to_mel(torch.tensor([f_min, f_max], device=device))
    mel_edges = torch.linspace(bounds[0], bounds[1], n_mels + 2, device=device)
    hz = _mel_to_hz(mel_edges)
    bins = torch.floor((n_fft + 1) * hz / sample_rate).long().clamp(0, n_fft // 2)
    fb = torch.zeros(n_mels, n_fft // 2 + 1, device=device)
    for m in range(n_mels):
        left, center, right = (int(v) for v in bins[m:m + 3])
        if center > left:
            fb[m, left:center] = torch.arange(center - left, device=device) / (center - left)
        if right > center:
            fb[m, center:right] = torch.arange(right - center, 0, -1, device=device) / (right - center)
    return fb


def log_mel_spectrogram(waveform: Tensor, sample_rate: int = 16_000, n_fft: int = 512,
                        hop_length: int = 160, win_length: int = 400,
                        n_mels: int = 80) -> Tensor:
    """Return log-mel features in ``[B, frames, n_mels]`` layout."""
    if waveform.ndim == 1:
        waveform = waveform[None]
    if waveform.shape[-1] <= n_fft // 2:
        waveform = F.pad(waveform, (0, n_fft // 2 + 1 - waveform.shape[-1]))
    window = torch.hann_window(win_length, device=waveform.device, dtype=waveform.dtype)
    spec = torch.stft(waveform, n_fft, hop_length, win_length, window,
                      return_complex=True, center=True).abs().pow(2)
    fb = mel_filterbank(sample_rate, n_fft, n_mels, device=waveform.device).to(waveform.dtype)
    mel = torch.einsum("mf,bft->bmt", fb, spec).clamp_min(1e-7).log()
    return mel.transpose(1, 2)


@torch.no_grad()
def raw_prosody_observations(waveform: Tensor, sample_rate: int = 16_000,
                             hop_length: int = 320, frame_length: int = 640,
                             f_min: float = 50.0, f_max: float = 400.0) -> Tensor:
    """Extract raw log-F0, log-energy and V/UV observations.

    Unlike :func:`prosody_observations`, absolute pitch and energy are kept so
    that a leakage probe can detect speaker-specific level cues. Unvoiced F0
    entries are zero. The extractor is intentionally non-differentiable; the
    attribution path starts at the returned interpretable observations.
    """
    if waveform.ndim == 1:
        waveform = waveform[None]
    if waveform.shape[-1] < frame_length:
        waveform = F.pad(waveform, (0, frame_length - waveform.shape[-1]))
    frames = waveform.unfold(-1, frame_length, hop_length)
    frames = frames - frames.mean(dim=-1, keepdim=True)
    window = torch.hann_window(frame_length, device=frames.device, dtype=frames.dtype)
    frames = frames * window
    energy = frames.pow(2).mean(dim=-1).clamp_min(1e-8).log()
    n_fft = 1 << int(math.ceil(math.log2(2 * frame_length - 1)))
    spectrum = torch.fft.rfft(frames, n=n_fft)
    corr = torch.fft.irfft(spectrum * spectrum.conj(), n=n_fft)[..., :frame_length]
    corr = corr / corr[..., :1].clamp_min(1e-8)
    lag_min = max(1, int(sample_rate / f_max))
    lag_max = min(frame_length - 1, int(sample_rate / f_min))
    if lag_max < lag_min:
        # Extremely short frames (mainly unit tests) cannot resolve F0.
        peak = torch.zeros_like(energy)
        lag = torch.full_like(energy, lag_min, dtype=torch.long)
    else:
        search = corr[..., lag_min:lag_max + 1]
        peak, offset = search.max(dim=-1)
        lag = offset + lag_min
    voiced = (peak > 0.30) & (energy > -12.0)
    f0 = sample_rate / lag.float()
    log_f0 = f0.clamp_min(1.0).log()
    return torch.stack([log_f0 * voiced, energy, voiced.float()], dim=-1)


@torch.no_grad()
def prosody_observations(waveform: Tensor, sample_rate: int = 16_000,
                         hop_length: int = 320, frame_length: int = 640,
                         f_min: float = 50.0, f_max: float = 400.0) -> Tensor:
    """Extract speaker-normalized log-F0, log-energy and V/UV observations.

    Pitch uses normalized autocorrelation, making this a self-contained
    replacement for the pitch/energy/VUV targets used to train the paper's MPM.
    """
    raw = raw_prosody_observations(
        waveform, sample_rate, hop_length, frame_length, f_min, f_max,
    )
    log_f0, energy, voiced_float = raw.unbind(dim=-1)
    voiced = voiced_float > 0.5
    values = []
    for obs, mask in ((log_f0, voiced), (energy, torch.ones_like(voiced))):
        count = mask.sum(dim=-1, keepdim=True).clamp_min(1)
        mean = (obs * mask).sum(dim=-1, keepdim=True) / count
        var = ((obs - mean).pow(2) * mask).sum(dim=-1, keepdim=True) / count
        values.append(((obs - mean) / var.sqrt().clamp_min(1e-4)) * mask)
    return torch.stack([values[0], values[1], voiced_float], dim=-1)


def crop_audio(waveform: Tensor, samples: int, random: bool = True) -> Tensor:
    if waveform.numel() >= samples:
        maximum = waveform.numel() - samples
        start = int(torch.randint(maximum + 1, ()).item()) if random and maximum else 0
        return waveform[start:start + samples]
    return F.pad(waveform, (0, samples - waveform.numel()))
