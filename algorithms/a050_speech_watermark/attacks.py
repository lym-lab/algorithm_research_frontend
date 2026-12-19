import numpy as np
import torch
from scipy.signal import butter, sosfreqz

SR = 16000


def add_noise(x, snr_db=30.0):
    p = x.pow(2).mean(-1, keepdim=True)
    n = torch.randn_like(x)
    return x + n * torch.sqrt(p / 10 ** (snr_db / 10))


_lp_cache = {}


def _lp_gain(n, device):
    key = (n, str(device))
    if key not in _lp_cache:
        sos = butter(16, 4000, btype='low', fs=SR, output='sos')
        _, h = sosfreqz(sos, worN=n // 2 + 1, fs=SR)
        _lp_cache[key] = torch.tensor(np.abs(h), dtype=torch.float32, device=device)
    return _lp_cache[key]


def lowpass(x):
    # 16阶巴特沃斯低通，在频域乘幅频响应
    n = x.shape[-1]
    X = torch.fft.rfft(x)
    return torch.fft.irfft(X * _lp_gain(n, x.device), n)


def drop_samples(x, k=1000):
    mask = torch.ones_like(x)
    idx = torch.rand_like(x).argsort(-1)[:, :k]
    mask.scatter_(1, idx, 0.0)
    return x * mask


ATTACKS = {'noise': add_noise, 'lowpass': lowpass, 'drop': drop_samples}


def random_attack(x, p, gen=None):
    if p <= 0:
        return x, ['none'] * x.shape[0]
    out = x.clone()
    names = []
    for i in range(x.shape[0]):
        if torch.rand(1, generator=gen).item() < p:
            name = list(ATTACKS)[torch.randint(3, (1,), generator=gen).item()]
            out[i:i + 1] = ATTACKS[name](x[i:i + 1])
        else:
            name = 'none'
        names.append(name)
    return out, names
