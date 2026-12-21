"""Blind gain compensation using the in-band frame's high-frequency pilot."""
import torch
from functools import lru_cache
import sync_frame as sync
from model import BITS

L = BITS * sync.WIDTH
PROFILES = ('linear', 'quarter', 'log', 'half', 'exp')


def curve(t, name):
    if name == 'linear': return t
    if name == 'quarter': return torch.sin(torch.pi*t/2)
    if name == 'log': return torch.log10(1+9*t)
    if name == 'half': return .5-.5*torch.cos(torch.pi*t)
    if name == 'exp': return t*2**(t-1)
    if name == 'clean': return torch.ones_like(t)
    raise ValueError('Invalid fade profile')


def envelope(pos, name):
    return curve(torch.minimum(pos,sync.N-1-pos)/(sync.N//2-1),name)


@lru_cache(maxsize=4)
def positions(device):
    return torch.arange(sync.GUARD, sync.N-sync.GUARD,device=device)


@torch.inference_mode()
def compensate(x, lag):
    # The pilot is bipolar in Haar pairs. Estimate its gain in 36 local windows.
    pos=positions(x.device)
    z=x[...,sync.GUARD+lag:sync.GUARD+lag+L]
    p=sync.pilot(x.device)[0][sync.GUARD:sync.GUARD+L:2]
    d=(z[...,::2]-z[...,1::2]).flatten()
    blocks=(d*p).reshape(36,-1).mean(1)
    candidates=[('clean',0)]+[(name,offset) for offset in ([0,lag] if lag else [0]) for name in PROFILES]
    grid=pos.view(36,-1)[:,5000]
    templates=torch.stack([envelope(grid+offset,name) for name,offset in candidates])
    scores=(templates@blocks)/templates.norm(dim=1)
    name,offset=candidates[int(scores.argmax())]
    gain=envelope(pos+offset,name).clamp_min(.035)
    return z/gain, name


@torch.inference_mode()
def extract(net,x):
    lag=sync.estimate(x)
    corrected,name=compensate(x,lag)
    return net.extract(corrected),lag,name
