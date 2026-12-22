"""Paper p.2 Algorithm A with explicit, configurable missing specifications.

paper_literal is the printed coefficient rule with a *hypothesized* sign decoder.
engineering_signed repairs the zero-bit threshold sign. Neither is claimed to
recover unspecified author code. Haar lifting, levels and sample index are assumptions.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np

@dataclass(frozen=True)
class Config:
    variant: str = "engineering_signed"
    eta: float = 0.02
    levels: int = 1
    block: int = 8
    row: int = 3
    col: int = 3
    nbits: int = 4096

    def __post_init__(self):
        if self.variant not in ("paper_literal", "engineering_signed"):
            raise ValueError("Unknown variant")
        if not math.isfinite(self.eta) or self.eta <= 0 or self.eta > 0.25:
            raise ValueError("eta must be finite and in (0, 0.25]")
        if self.levels not in (1, 2) or self.block != 8:
            raise ValueError("levels must be 1 or 2; block size is 8")
        if not 0 <= self.row < 8 or not 0 <= self.col < 8:
            raise ValueError("Coefficient index outside block")
        if not isinstance(self.nbits, int) or not 1 <= self.nbits <= 65536:
            raise ValueError("nbits must be an integer in [1, 65536]")

    def public(self):
        return asdict(self)

def _validate(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)):
        raise ValueError("Audio must be a nonempty finite mono vector")
    if np.max(np.abs(x)) > 1:
        raise ValueError("Audio peak exceeds normalized PCM range")
    if x.size > 2**22:
        raise ValueError("Audio exceeds 4,194,304 samples (square padding resource limit)")
    return x

def matrix_side(length, levels=1):
    minimum = 8 * 2**levels
    return max(minimum, 2**math.ceil(math.log2(max(1, math.ceil(math.sqrt(length))))))

def capacity(length, config=Config()):
    n = matrix_side(length, config.levels)
    return ((n // 2**config.levels) // 8)**2

def lifting_forward(a):
    """Separable Haar lifting: d=o-e, s=e+d/2. LH = low rows/high columns."""
    d = a[:, 1::2] - a[:, ::2]
    s = a[:, ::2] + 0.5*d
    hl = s[1::2] - s[::2]
    ll = s[::2] + 0.5*hl
    hh = d[1::2] - d[::2]
    lh = d[::2] + 0.5*hh
    return ll, lh, hl, hh

def lifting_inverse(bands):
    ll, lh, hl, hh = bands
    s = np.empty((ll.shape[0]*2, ll.shape[1]))
    d = np.empty_like(s)
    s[::2] = ll - 0.5*hl
    s[1::2] = hl + s[::2]
    d[::2] = lh - 0.5*hh
    d[1::2] = hh + d[::2]
    a = np.empty((s.shape[0], s.shape[1]*2))
    a[:, ::2] = s - 0.5*d
    a[:, 1::2] = d + a[:, ::2]
    return a

def _transform(x, cfg):
    n = matrix_side(len(x), cfg.levels)
    a = np.pad(x, (0, n*n-len(x))).reshape(n, n)
    bands = []
    for _ in range(cfg.levels):
        b = list(lifting_forward(a)); bands.append(b); a = b[0]
    return bands, n

def _indices(lh, cfg):
    width = lh.shape[1] // 8
    count = (lh.shape[0]//8) * width
    if cfg.nbits > count:
        raise ValueError(f"Capacity {count} bits is smaller than requested {cfg.nbits}")
    idx = np.arange(cfg.nbits)
    return (idx//width)*8+cfg.row, (idx%width)*8+cfg.col

def embed(audio, sample_rate, payload_bits, config=Config()):
    x = _validate(audio)
    bits = np.asarray(payload_bits)
    if bits.ndim != 1 or bits.size != config.nbits or not np.all((bits==0)|(bits==1)):
        raise ValueError(f"Exactly {config.nbits} binary bits are required")
    if not isinstance(sample_rate, (int, np.integer)) or not 8000 <= sample_rate <= 192000:
        raise ValueError("Unsupported sample rate")
    bands, n = _transform(x, config)
    lh = bands[-1][1]
    r, c = _indices(lh, config)
    old = lh[r,c].copy()
    # Paper p.2 Algorithm A step 7; the negative eta is an explicit repair.
    zero_eta = config.eta if config.variant == "paper_literal" else -config.eta
    lh[r,c] = np.where(bits==1, np.maximum(0.25*old, config.eta),
                       np.minimum(-0.25*old, zero_eta))
    a = lifting_inverse(bands[-1])
    for b in reversed(bands[:-1]):
        b[0] = a; a = lifting_inverse(b)
    y = a.ravel()
    peak = float(np.max(np.abs(y)))
    # Reject rather than normalize/clip and silently change the algorithm.
    if peak >= 1:
        raise ValueError(f"Embedding would overflow PCM (peak={peak:.4f}); lower input gain explicitly")
    return {"audio": y, "sample_rate": int(sample_rate), "matrix_side": n,
            "input_samples": len(x), "output_samples": len(y),
            "padding_samples": len(y)-len(x), "capacity_bits": capacity(len(x),config),
            "payload_bits": len(bits), "payload_bps": len(bits)/(len(y)/sample_rate),
            "config": config.public(), "peak": peak}

def extract(audio, sample_rate, config=Config()):
    """No original audio, reference bits, embed result, or session state accepted."""
    x = _validate(audio)
    n = math.isqrt(len(x))
    if n*n != len(x) or n != matrix_side(len(x), config.levels):
        raise ValueError("Extraction expects the padded square-length WAV; do not trim its tail")
    if not 8000 <= sample_rate <= 192000:
        raise ValueError("Unsupported sample rate")
    bands, _ = _transform(x,config)
    lh = bands[-1][1]; r,c = _indices(lh,config)
    values = lh[r,c]
    # Paper omits the actual decoder. A public zero threshold is our assumption.
    return {"bits": (values>0).astype(np.uint8), "decision_values": values,
            "uncertain_bits": int(np.count_nonzero(np.abs(values)<config.eta/4)),
            "status": "bits_only_no_presence_detector", "config": config.public()}
