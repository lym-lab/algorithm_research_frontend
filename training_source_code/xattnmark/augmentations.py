"""The 16 audio edits used for training and evaluation.

identity + bandpass/highpass/lowpass/speed/resample/boost/duck/echo/pink_noise/
white_noise/smooth/aac/mp3/encodec + crop.

Non-differentiable codec edits use a straight-through estimator so gradients flow
back to the generator.
"""
from __future__ import annotations

from fractions import Fraction
import os
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.nn import functional as F

try:
    import torchaudio.functional as AF
except ImportError:  # pragma: no cover
    AF = None

try:
    import encodec as encodec_lib
except ImportError:  # pragma: no cover
    encodec_lib = None

from .codec import ffmpeg_compress

EDIT_NAMES = [
    "identity",
    "bandpass",
    "highpass",
    "lowpass",
    "speed",
    "resample",
    "boost",
    "duck",
    "echo",
    "pink_noise",
    "white_noise",
    "smooth",
    "aac",
    "mp3",
    "encodec",
    "crop",
]
NUM_EDITS = len(EDIT_NAMES)


def _straight_through(fn, x: torch.Tensor) -> torch.Tensor:
    """Apply fn to detached x and pass gradients straight through to x."""
    with torch.no_grad():
        out = fn(x.detach())
    if not torch.is_tensor(out):
        out = torch.as_tensor(out, device=x.device, dtype=x.dtype)
    out = out.to(device=x.device, dtype=x.dtype)
    return x + (out - x.detach())


def _fix_length(x: torch.Tensor, length: int) -> torch.Tensor:
    if x.shape[-1] == length:
        return x
    if x.shape[-1] > length:
        return x[..., :length]
    pad = torch.zeros(*x.shape[:-1], length - x.shape[-1], device=x.device, dtype=x.dtype)
    return torch.cat([x, pad], dim=-1)


def pink(x: torch.Tensor, std: float = 0.01) -> torch.Tensor:
    f = torch.fft.rfftfreq(x.size(-1), device=x.device)
    amp = torch.zeros_like(f)
    amp[1:] = f[1:].rsqrt()
    noise = torch.fft.irfft(torch.fft.rfft(torch.randn_like(x)) * amp, n=x.size(-1))
    return x + std * noise / noise.std(-1, keepdim=True, unbiased=False).clamp_min(1e-10)


class Augmentations:
    def __init__(
        self,
        sample_rate: int = 16000,
        device: Optional[torch.device] = None,
        enable_encodec: bool = True,
    ):
        self.sample_rate = sample_rate
        self.device = device
        self._encodec = None
        self.enable_encodec = enable_encodec
        self.expected_nq = 16

    def boost(self, x: torch.Tensor) -> torch.Tensor:
        return x * 1.2

    def duck(self, x: torch.Tensor) -> torch.Tensor:
        return x * 0.8

    def white_noise(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.randn_like(x) * 0.001

    def pink_noise(self, x: torch.Tensor) -> torch.Tensor:
        return pink(x)

    def smooth(self, x: torch.Tensor) -> torch.Tensor:
        ws = int(torch.randint(2, 11, (1,)).item())
        kernel = torch.ones(1, 1, ws, device=x.device, dtype=x.dtype) / ws
        return F.conv1d(x, kernel, padding=ws - 1)[..., : x.shape[-1]]

    def echo(self, x: torch.Tensor) -> torch.Tensor:
        duration = float(torch.empty(1).uniform_(0.1, 0.5).item())
        volume = float(torch.empty(1).uniform_(0.1, 0.5).item())
        n = int(self.sample_rate * duration)
        if n <= 0:
            return x
        delayed = torch.zeros_like(x) if n >= x.shape[-1] else F.pad(x[..., :-n], (n, 0))
        return x + volume * delayed

    def highpass(self, x: torch.Tensor) -> torch.Tensor:
        return AF.highpass_biquad(x, self.sample_rate, 500.0, Q=0.707)

    def lowpass(self, x: torch.Tensor) -> torch.Tensor:
        return AF.lowpass_biquad(x, self.sample_rate, 5000.0, Q=0.707)

    def bandpass(self, x: torch.Tensor) -> torch.Tensor:
        y = AF.highpass_biquad(x, self.sample_rate, 300.0, Q=0.707)
        return AF.lowpass_biquad(y, self.sample_rate, 8000.0, Q=0.707)

    def resample(self, x: torch.Tensor) -> torch.Tensor:
        up = AF.resample(x, self.sample_rate, 32000)
        down = AF.resample(up, 32000, self.sample_rate)
        return _fix_length(down, x.shape[-1])

    def speed(self, x: torch.Tensor) -> torch.Tensor:
        factor = float(torch.empty(1).uniform_(0.8, 1.2).item())
        new_sr = max(1, int(self.sample_rate / factor))
        rate = Fraction(new_sr, self.sample_rate).limit_denominator(512)
        y = AF.resample(x, rate.denominator, rate.numerator)
        return _fix_length(y, x.shape[-1])

    def aac(self, x: torch.Tensor) -> torch.Tensor:
        return _straight_through(lambda z: ffmpeg_compress(z, self.sample_rate, "aac"), x)

    def mp3(self, x: torch.Tensor) -> torch.Tensor:
        return _straight_through(lambda z: ffmpeg_compress(z, self.sample_rate, "mp3"), x)

    def encodec(self, x: torch.Tensor) -> torch.Tensor:
        if self._encodec is None:
            if not self.enable_encodec or encodec_lib is None:
                raise RuntimeError("encodec package is not available")
            with torch.random.fork_rng(devices=[]):
                pkg_root = Path(__file__).resolve().parents[1]
                repository = pkg_root / "weights"
                if not repository.exists():
                    repository = pkg_root.parent / "weights"
                model = encodec_lib.EncodecModel.encodec_model_24khz(repository=repository)
            # Paper: 16 codebooks (12 kbps on the 24 kHz EnCodec model).
            model.set_target_bandwidth(12.0)
            self._encodec = model.to(x.device).eval()
        model = self._encodec

        def fn(z: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                chunk = 8 if (z.shape[-1] > self.sample_rate and z.shape[0] > 8) else z.shape[0]
                chunk = min(chunk, int(os.environ.get("XM_CODEC_CHUNK", "32")))
                outs = []
                for s in range(0, z.shape[0], chunk):
                    zz = z[s : s + chunk]
                    z24 = AF.resample(zz, self.sample_rate, 24000)
                    frames = model.encode(z24)
                    if any(codes.shape[1] != self.expected_nq for codes, _ in frames):
                        raise RuntimeError("Incorrect EnCodec codebook count")
                    y = model.decode(frames)
                    y16 = AF.resample(y, 24000, self.sample_rate)
                    outs.append(_fix_length(y16, zz.shape[-1]))
                return torch.cat(outs, dim=0)

        return _straight_through(fn, x)

    def apply_audio_edit(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Apply one audio edit (excluding crop) to x [B, 1, T]."""
        if name == "identity":
            return x
        dispatch = {
            "boost": self.boost,
            "duck": self.duck,
            "white_noise": self.white_noise,
            "pink_noise": self.pink_noise,
            "smooth": self.smooth,
            "echo": self.echo,
            "highpass": self.highpass,
            "lowpass": self.lowpass,
            "bandpass": self.bandpass,
            "resample": self.resample,
            "speed": self.speed,
            "aac": self.aac,
            "mp3": self.mp3,
            "encodec": self.encodec,
        }
        if name not in dispatch:
            raise ValueError(f"Unknown audio edit: {name}")
        return dispatch[name](x)

    def apply_pair(
        self,
        name: str,
        y: torch.Tensor,
        y_wm: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        crop_pool: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply the same edit to clean y and watermarked y_wm."""
        B, C, T = y.shape
        if mask is None:
            mask = torch.ones(B, C, T, device=y.device, dtype=y.dtype)
        if name == "crop":
            # Each batch item draws its own action, k, and segment starts.
            probs = torch.rand(B, 1, 1, device=y.device)
            k = torch.randint(1, 6, (B, 1, 1), device=y.device)
            length = T // (2 * k)
            starts = (torch.rand(B, 5, 1, device=y.device) * (T - length + 1)).long()
            t = torch.arange(T, device=y.device)[None, None, :]
            active = torch.arange(5, device=y.device)[None, :, None] < k
            change = (active & (t >= starts) & (t < starts + length)).any(1, keepdim=True) & (
                probs < 0.8
            )
            if crop_pool is not None:
                other = crop_pool.to(y).reshape(-1, 1, T)
                other = other[torch.randint(len(other), (B,), device=y.device)]
            elif B > 1:
                other = y[
                    (torch.arange(B, device=y.device) + torch.randint(1, B, (B,), device=y.device))
                    % B
                ]
            else:
                other = y
            replacement = torch.where(
                probs < 0.2, torch.zeros_like(y), torch.where(probs < 0.4, other, y)
            )
            clean = torch.where(change, replacement, y)
            return clean, torch.where(change, replacement, y_wm), mask * (~change)
        if name in ("pink_noise", "white_noise"):
            noise = self.apply_audio_edit(name, torch.zeros_like(y))
            return y + noise, y_wm + noise, mask
        aug_cat = self.apply_audio_edit(name, torch.cat([y, y_wm], dim=0))
        return aug_cat[:B], aug_cat[B:], mask
