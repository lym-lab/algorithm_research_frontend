from pathlib import Path
from math import gcd
import random

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from model import RATE, BITS


def files(root):
    paths = sorted(p for p in Path(root).rglob("*")
                   if p.suffix.lower() in (".wav",".flac",".mp3",".ogg") and p.is_file())
    if not paths:
        raise ValueError(f"No audio found in {root}")
    return paths


def read(path):
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    x = data.mean(1)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError(f"Invalid audio: {path}")
    if sr != RATE:
        g = gcd(sr, RATE)
        x = resample_poly(x, RATE // g, sr // g)
    return torch.from_numpy(x).view(1, 1, -1)


def segment(x, n, training=False):
    if x.size(-1) < n:
        return torch.nn.functional.pad(x, (0, n - x.size(-1)))
    offset = random.randint(0, x.size(-1)-n) if training else 0
    return x[..., offset:offset+n]


def synth(batch, n, device):
    # Independent random chords, for integration checks only.
    t = torch.arange(n, device=device) / RATE
    f = 100 + torch.rand(batch, 5, 1, device=device) * 1400
    phase = torch.rand_like(f) * (2 * torch.pi)
    return (.09 * torch.sin(2 * torch.pi * f * t + phase)).sum(1, keepdim=True)


def message(batch, device):
    return torch.randint(0, 2, (batch, BITS), device=device).float() * 2 - 1


def metrics(x, y, msg, prediction):
    snr = 20 * torch.log10(x.norm(dim=-1).clamp_min(1e-9) /
                          (x-y).norm(dim=-1).clamp_min(1e-9))
    same = (msg > 0) == (prediction > 0)
    return dict(acc_pct=100*same.float().mean().item(),
                exact_pct=100*same.all(-1).float().mean().item(),
                snr_db=snr.mean().item())
