"""High-rate local implementations for A48's 1024-bit message per interval.

All three use the same 32 nonoverlapping PCM frames at a fixed public origin.
No host signal or target enters the receive path. These are separate from v1/v3
development baselines, which require substantially more than four seconds.
"""
from functools import lru_cache

import numpy as np
from scipy.linalg import hadamard

METHODS = ('qim','ssaw','phase')
CARRIERS = np.arange(48,208,5)
FRAME = 1024
COUNT = 32
VERSION = 'b-a48-32x32-v1'


@lru_cache(maxsize=10)
def codes(seed):
    # 32 mutually orthogonal BPSK sequences with a seeded chip scrambler.
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.,1.], FRAME)
    return (hadamard(FRAME, dtype=np.int8)[1:33, rng.permutation(FRAME)] * signs) / np.sqrt(FRAME)


def frames(x):
    if x.ndim != 1 or len(x) < FRAME*COUNT or not np.isfinite(x).all():
        raise ValueError('Insufficient finite mono input')
    return x[:FRAME*COUNT].reshape(COUNT,FRAME)


def step(mag):
    keep = np.ones(513,dtype=bool)
    keep[CARRIERS] = False
    keep[[0,-1]] = False
    return np.maximum(.075,.08*np.sqrt(np.mean(mag[:,keep]**2,axis=1,keepdims=True)))


def embed(x, bits, method, seed):
    if bits.shape != (1024,) or not np.isin(bits,(0,1)).all():
        raise ValueError('Expected exactly 1024 binary values')
    out = np.asarray(x,dtype='d').copy()
    f = frames(out)
    b = bits.astype('d').reshape(COUNT,COUNT)
    if method=='ssaw':
        # Total additive RMS is 4% of frame RMS, divided across all carriers.
        scale = np.maximum(4/32768,.04*np.sqrt(np.mean(f*f,axis=1,keepdims=True)))
        f += scale*np.sqrt(FRAME/COUNT)*((2*b-1)@codes(seed))
    elif method in ('qim','phase'):
        z = np.fft.rfft(f)
        a = z[:,CARRIERS]
        if method=='qim':
            delta=step(np.abs(z))
            q = 2*np.rint((np.abs(a)/delta-b)/2)+b
            z[:,CARRIERS]=delta*q*np.exp(1j*np.angle(a))
        else:
            c = z[:,CARRIERS+1]
            middle = np.angle(np.exp(1j*np.angle(a))+np.exp(1j*np.angle(c)))
            diff = (2*b-1)*np.pi/4
            z[:,CARRIERS] = np.maximum(.04,np.abs(a))*np.exp(1j*(middle+diff))
            z[:,CARRIERS+1] = np.maximum(.04,np.abs(c))*np.exp(1j*(middle-diff))
        f[:] = np.fft.irfft(z,n=FRAME)
    else:
        raise ValueError(method)
    return np.clip(np.floor(out*32768),-32768,32767)/32768


def extract(x,method,seed):
    f = frames(np.asarray(x,dtype='d'))
    if method=='ssaw':
        b = (f@codes(seed).T)>=0
    elif method in ('qim','phase'):
        z=np.fft.rfft(f)
        if method=='qim':
            b=np.rint(np.abs(z[:,CARRIERS])/step(np.abs(z)))%2
        else:
            b=(z[:,CARRIERS]*np.conj(z[:,CARRIERS+1])).imag>=0
    else:
        raise ValueError(method)
    return b.astype('u1').ravel()
