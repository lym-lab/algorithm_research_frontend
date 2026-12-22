"""V3: length-preserving block Haar approximation + DCT pair modulation.
Payload length, key and coding profile are agreed by sender and receiver.
"""
import hashlib
import hmac
import zlib
from dataclasses import dataclass
import numpy as np
from scipy.fft import dct, idct
from .core import _validate

FRAME = 1024
# Haar approximation (pair averages, orthonormal normalization). DCT spacing sr/2048.
LOW = np.arange(64, 112, 2)
BANDS = np.r_[LOW[:18], np.arange(144, 156, 2)]
DATA = np.unpackbits(np.arange(16, dtype=np.uint8)[:, None], axis=1)[:, 4:]
PARITY = np.array([[1,1,0],[1,0,1],[0,1,1],[1,1,1]])
CODE = np.c_[DATA, DATA @ PARITY % 2].astype(np.uint8)
SIGNS = 2.0 * CODE - 1


@dataclass(frozen=True)
class Profile:
    strength: float = .24
    adaptive: bool = True
    ecc: bool = True
    copies: int = 15
    multiband: bool = True
    shuffle: bool = True

    def __post_init__(self):
        if not .01 <= self.strength <= 1 or not 1 <= self.copies <= 31:
            raise ValueError("Invalid V3 strength or redundancy")


def _tag(raw, key):
    if key:
        return hmac.digest(key.encode(), b'V3-tag\0'+raw, 'sha256')[:16]
    return zlib.crc32(raw).to_bytes(4, 'big')


def _plan(n, size, key, profile):
    if not isinstance(size, int) or not 8 <= size <= 8192 or size % 8:
        raise ValueError("V3 payload needs whole bytes (8..8192 bits)")
    frames = n // FRAME
    count = frames * len(BANDS)
    coded = (size + (128 if key else 32)) // 4 * (7 if profile.ecc else 4)
    repeats = min(profile.copies, count // coded)
    if not repeats:
        raise ValueError(f"音频太短，至少需要 {(coded+23)//24*FRAME} 个采样点，请减少负载或换长音频")
    seed = hmac.digest(key.encode(), b'V3-slots', 'sha256')
    slots = np.arange(count)
    if profile.shuffle:
        np.random.default_rng(int.from_bytes(seed[:16], 'big')).shuffle(slots)
    pos = slots[:coded*repeats]
    return pos//24, (BANDS if profile.multiband else LOW)[pos%24], repeats


def _frames(x):
    frames = x[:len(x)//FRAME*FRAME].reshape(-1, FRAME)
    approx = (frames[:, ::2] + frames[:, 1::2]) / np.sqrt(2)
    return frames, dct(approx, norm='ortho')


def embed_v3(x, bits, key='', profile=Profile()):
    x = _validate(x)
    bits = np.asarray(bits)
    if bits.ndim != 1 or not np.isin(bits, [0,1]).all():
        raise ValueError("Expected binary vector")
    f, j, copies = _plan(len(x), len(bits), key, profile)
    raw = np.packbits(bits.astype(np.uint8)).tobytes()
    framed = np.unpackbits(np.frombuffer(raw + _tag(raw,key), np.uint8))
    if profile.ecc:
        framed = CODE[framed.reshape(-1,4) @ [8,4,2,1]].ravel()
    positive = np.tile(framed,copies).astype(bool)
    frames, c = _frames(x)
    rms = np.sqrt(np.mean(frames**2,axis=1))
    if rms.max() < .0001:
        raise ValueError("静音无可用载体")
    # Limited floor for quiet intervals. No synthetic samples appended.
    gain = np.clip(rms, .055, .16) if profile.adaptive else np.full(len(rms), .065)
    margin = profile.strength * gain[f]
    a,b = c[f,j], c[f,j+1]
    high,low = np.where(positive,abs(a),abs(b)), np.where(positive,abs(b),abs(a))
    gap = np.maximum(0, margin - (high-low))
    decrease = np.minimum(gap/2,low)
    up,down = high + gap - decrease, low - decrease
    diff = np.zeros_like(c)
    diff[f,j] = np.copysign(np.where(positive,up,down), a) - a
    diff[f,j+1] = np.copysign(np.where(positive,down,up), b) - b
    y = x.copy()
    y[:frames.size] += np.repeat(idct(diff,norm='ortho') / np.sqrt(2),2,axis=1).ravel()
    if np.max(np.abs(y)) >= 32767/32768:
        raise ValueError("嵌入后超过 PCM 范围，请先降低输入增益")
    return y,copies


def extract_v3(x, size, key='', search=0, profile=Profile()):
    x = _validate(x)
    if not 0 <= search <= 32:
        raise ValueError("Search range is 0..32")
    f,j,copies = _plan(len(x),size,key,profile)
    first = None
    for shift in range(search+1):
        candidate = x if shift == 0 else np.r_[np.zeros(shift),x[:-shift]]
        _, c = _frames(candidate)
        votes = (abs(c[f,j])-abs(c[f,j+1])).reshape(copies,-1)
        # Bounded soft votes limit the influence of outlying spectral peaks.
        scores = np.tanh(votes/.006).sum(axis=0)
        if profile.ecc:
            bits = DATA[(scores.reshape(-1,7) @ SIGNS.T).argmax(axis=1)].ravel()
        else:
            bits = (scores>0).astype(np.uint8)
        raw = np.packbits(bits).tobytes()
        valid = hmac.compare_digest(_tag(raw[:size//8],key),raw[size//8:])
        result = dict(bits=bits[:size].copy(), valid=valid, copies=copies,
                      authenticated=bool(key and valid), shift=shift if valid else None)
        if valid:
            return result
        if first is None:
            first=result
    return first
