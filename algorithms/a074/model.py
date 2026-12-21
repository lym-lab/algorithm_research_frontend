"""A074. Tensor layout [batch, 1, samples], message [batch, 100]."""
import math
import torch
from torch import nn
from torch.nn import functional as F

BITS = 100
RATE = 44100


def dwt(x):
    # Single-level orthonormal Haar, even-length inputs only.
    a, b = x[..., ::2], x[..., 1::2]
    return (a + b) / math.sqrt(2), (a - b) / math.sqrt(2)


def idwt(low, high):
    return torch.stack((low + high, low - high), dim=-1).flatten(-2) / math.sqrt(2)


def block(i, o):
    return nn.Sequential(nn.Conv1d(i, o, 3, padding=1),
                         nn.LeakyReLU(0.2), nn.InstanceNorm1d(o))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.message = nn.Conv1d(1, 16, 3, padding=1)
        self.first = block(1, 16)
        # Fig. 2, input always includes expanded message, extra 16 at 3,6,10.
        channels = [(32,16), (48,16), (32,32), (48,32), (64,64),
                    (80,64), (80,128), (144,128), (160,128)]
        self.layers = nn.ModuleList(block(i, o) for i, o in channels)
        self.out = nn.Conv1d(128, 1, 3, padding=1)
        nn.init.normal_(self.out.weight, std=0.002)
        nn.init.zeros_(self.out.bias)

    def forward(self, low, msg):
        m = self.message(F.interpolate(msg[:, None], size=low.size(-1), mode="nearest"))
        h = initial = self.first(low)
        for j, layer in enumerate(self.layers, 2):
            parts = [h, m, initial] if j in (3, 6, 10) else [h, m]
            h = layer(torch.cat(parts, 1))
        return low + self.out(h)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = block(1, 16)
        self.second = block(16, 16)
        self.layers = nn.ModuleList(block(i, o) for i, o in
                                    [(32,32), (48,32), (48,64), (80,64),
                                     (80,128), (144,128)])
        self.head = nn.Sequential(nn.Conv2d(128, 1, (1, 3), padding=(0, 1)),
                                  nn.Conv2d(1, 1, 1))

    def forward(self, low):
        initial = self.first(low)
        h = self.second(initial)
        for layer in self.layers:
            h = layer(torch.cat([h, initial], 1))
        # Fig. 3 does not specify reshaping. One row per bit, pool over time.
        h = h.reshape(h.shape[0], h.shape[1], BITS, -1)
        return self.head(h).mean(-1).squeeze(1)


class Watermark(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.adversary = nn.Sequential(block(1,16), block(16,32), block(32,64),
                                        block(64,128), block(128,128), nn.Conv1d(128,1,1))

    def embed(self, x, msg):
        a, d = dwt(x)
        return idwt(self.encoder(a, msg), d)

    def extract(self, x):
        return self.decoder(dwt(x)[0])


def distortion(x, kind, level=20, env=None):
    """Length preserving. First three are used during training."""
    n = x.size(-1)
    if kind in ("gaussian", "environment"):
        z = torch.randn_like(x) if kind == "gaussian" else env
        if z is None or z.shape != x.shape:
            raise ValueError("Provide matching environmental noise")
        ratio = x.norm(dim=-1, keepdim=True) / z.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return x + z * ratio * 10 ** (-level / 20)
    if kind in ("bandpass", "lowpass"):
        freq = torch.fft.rfftfreq(n, d=1/RATE, device=x.device)
        mask = (freq >= 100) & (freq <= 12000) if kind == "bandpass" else freq <= 4000
        return torch.fft.irfft(torch.fft.rfft(x.float()) * mask, n=n)
    if kind in ("reverb", "echo"):
        taps = [(397, .25), (811, .15), (1703, .08)] if kind == "reverb" else [(2000, .5)]
        return x + sum(g * F.pad(x[..., :-k], (k,0)) for k, g in taps if k < n)
    if kind == "clean":
        return x
    if kind == "fade":
        return x * (1 - torch.linspace(-1,1,n,device=x.device).abs())
    if kind == "shift":
        k = int(level)
        if not 0 < k < n:
            raise ValueError("Shift must be positive and shorter than input")
        return F.pad(x[..., :-k], (k,0))
    if kind == "volume":
        return x * level
    if kind == "resample":
        y = F.interpolate(x, size=int(.9*n), mode="linear", align_corners=False)
        return F.interpolate(y, size=n, mode="linear", align_corners=False)
    if kind == "median":
        return F.pad(x, (1,1), mode="reflect").unfold(-1,3,1).median(-1).values
    raise ValueError(kind)
