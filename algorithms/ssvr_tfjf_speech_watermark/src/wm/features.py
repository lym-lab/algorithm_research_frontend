"""Feature construction for the SSVR / TFJF watermarking method.

Implements Sect. 3.1 of
    F. Xu, J. Li, X. Xu, "A Robust Watermarking Method for Speech Legitimacy
    Authentication Based on SSVR and TFJF", Circuits Syst Signal Process 45,
    1374-1401 (2026).

Two features are built:

* **TFJF** (time-frequency joint feature) — used to *classify* speech frames so
  that the watermark embedding depth can be adapted per frame.
* **SSVR** (segmental singular values ratio) — used to *carry* the watermark:
  the payload bit is written into the ratio between the DTCWT-SVD singular
  values of two sub-segments of a frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from .dtcwt import DTCWT

__all__ = [
    "WatermarkConfig",
    "frame_signal",
    "mfcc",
    "mfcc_filterbank",
    "compute_energy",
    "weighted_energy",
    "compute_tfjf",
    "select_embedding_frames",
    "split_frame",
    "ssvr_of_frame",
    "compute_ssvr",
    "FrameInfo",
]


@dataclass
class WatermarkConfig:
    """All tunable parameters of the method (defaults follow the paper)."""

    # --- payload ---------------------------------------------------------
    n_bits: int = 500           # ln, number of frames == number of payload bits
    frame_len: int = 320        # lf, samples per frame (320 @16kHz == 20 ms)
    fs: int = 16000

    # --- DTCWT / SSVR ----------------------------------------------------
    dtcwt_levels: int = 3
    sampling_interval: int = 8  # j, in samples. 8, lf/8=40, lf/2=160 etc.
    embed_depth: float | None = None  # d; None -> use TFJF adaptive depths
    depth_high: float = 0.2     # d for the top-20% TFJF-H frames (WEI1)
    depth_mid: float = 0.3      # d for WEI2
    depth_low: float = 0.4      # d for WEI3

    # --- TFJF ------------------------------------------------------------
    n_mel: int = 22
    n_mfcc: int = 11
    n_fft: int = 512
    top_ratio: float = 0.20     # |WEI1| / ln
    mid_ratio: float = 0.50     # |WEI2| / |I'2|

    # --- misc ------------------------------------------------------------
    seed: int = 20260315

    def resolved_depth(self) -> float:
        return self.embed_depth if self.embed_depth is not None else self.depth_mid

    def to_dict(self) -> Dict:
        return dict(self.__dict__)


# ---------------------------------------------------------------------------
# Framing
# ---------------------------------------------------------------------------
def frame_signal(x: np.ndarray, frame_len: int) -> np.ndarray:
    """Split ``x`` into **non-overlapping** frames of ``frame_len`` samples.

    Mirrors Eq. (2) of the paper (``lf = l / ln``).  A trailing incomplete
    frame is dropped, exactly as stated in the paper.
    """
    x = np.asarray(x, dtype=float)
    n = len(x) // frame_len
    if n == 0:
        raise ValueError(
            f"signal ({len(x)} samples) shorter than one frame ({frame_len})"
        )
    return x[: n * frame_len].reshape(n, frame_len)


# ---------------------------------------------------------------------------
# MFCC (self-contained, no librosa dependency)
# ---------------------------------------------------------------------------
def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mfcc_filterbank(
    n_filters: int, n_fft: int, fs: int, fmin: float = 0.0, fmax: float | None = None
) -> np.ndarray:
    """Triangular mel filterbank, shape ``(n_filters, n_fft//2+1)``."""
    fmax = fs / 2 if fmax is None else fmax
    mel_points = np.linspace(
        _hz_to_mel(np.array(fmin)), _hz_to_mel(np.array(fmax)), n_filters + 2
    )
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / fs).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)

    fb = np.zeros((n_filters, n_fft // 2 + 1))
    for m in range(1, n_filters + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center == left:
            center = min(left + 1, n_fft // 2)
        if right == center:
            right = min(center + 1, n_fft // 2)
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / max(center - left, 1)
        for k in range(center, right):
            fb[m - 1, k] = (right - k) / max(right - center, 1)
    return fb


def _dct_matrix(n_out: int, n_in: int) -> np.ndarray:
    n = np.arange(n_in)
    k = np.arange(n_out)[:, None]
    d = np.cos(np.pi * k * (2 * n + 1) / (2 * n_in))
    d[:, 0] *= 1.0 / np.sqrt(2.0)
    return d * np.sqrt(2.0 / n_in)


def mfcc(
    frames: np.ndarray,
    fs: int = 16000,
    n_mel: int = 22,
    n_mfcc: int = 11,
    n_fft: int = 512,
) -> np.ndarray:
    """MFCC matrix of shape ``(n_frames, n_mfcc)``.

    Mirrors MATLAB ``melcepstrum``: Hamming window -> power FFT -> mel
    filterbank -> log -> DCT-II.  No pre-emphasis and no cepstral mean
    normalisation, matching the MATLAB defaults used by the paper.
    """
    frames = np.asarray(frames, dtype=float)
    n_frames, frame_len = frames.shape
    n_fft = max(n_fft, frame_len)
    win = np.hamming(frame_len)
    spec = np.fft.rfft(frames * win, n=n_fft)
    power = (np.abs(spec) ** 2) / n_fft
    fb = mfcc_filterbank(n_mel, n_fft, fs)
    mel_energy = power @ fb.T
    log_mel = np.log(np.maximum(mel_energy, 1e-10))
    dct = _dct_matrix(n_mfcc, n_mel)
    return log_mel @ dct.T


# ---------------------------------------------------------------------------
# Energy / weighted energy
# ---------------------------------------------------------------------------
def compute_energy(frames: np.ndarray) -> np.ndarray:
    """Frame energy, Eq. (4): ``E(i) = sum_{n=1}^{lf-1} X_i(n)^2``."""
    frames = np.asarray(frames, dtype=float)
    return np.sum(frames[:, : frames.shape[1] - 1] ** 2, axis=1)


def weighted_energy(E: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted energies ``WHE`` (high) and ``WME`` (medium), Eqs. (5)-(6).

    The paper writes the formula on *raw* frame energies, in which case the
    shape of ``WME`` depends on the arbitrary amplitude scale of the signal.
    We therefore normalise the energy to ``[0, 1]`` (``E / max(E)``) before
    applying Eq. (6); this preserves every boundary condition the paper
    states explicitly:

        E = 0     -> WHE = 0,   WME = E_min
        E = E_med -> WHE = ..., WME = 1
        E = E_max -> WHE = 1,   WME = E_min

    Returns ``(WHE, WME)``.
    """
    E = np.asarray(E, dtype=float)
    e_max = float(np.max(E))
    if e_max <= 0:
        z = np.zeros_like(E)
        return z, z.copy()
    e = E / e_max
    e_min = float(np.min(e))
    e_med = float(np.median(e))

    whe = e**2  # Eq. (6) first line, E_max normalised to 1.

    denom = e_med * (1.0 - e_med)
    if abs(denom) < 1e-12:
        wme = np.full_like(e, e_min)
    else:
        wme = (e_min - 1.0) * (e**2 - e) / denom + e_min  # Eq. (6) second line
    return whe, wme


# ---------------------------------------------------------------------------
# TFJF
# ---------------------------------------------------------------------------
def _compress_mfcc_by_svd(mfcc_mat: np.ndarray, energy: np.ndarray) -> np.ndarray:
    """Reduce the ``(ln x n_mfcc)`` MFCC matrix to ``(ln x 1)`` via SVD.

    Eq. (3): ``MFCC = U S V^T`` and the feature vector is the first column of
    ``S``, i.e. the first principal component scores ``sigma_1 * u_1``.

    The sign of a singular vector is arbitrary; we canonicalise it so that the
    score correlates positively with frame energy.  The paper uses TFJF-H to
    pick the *highest energy* frames, which is only well defined with this
    sign convention.
    """
    u, s, _ = np.linalg.svd(mfcc_mat, full_matrices=False)
    score = s[0] * u[:, 0]
    if float(np.dot(score, energy)) < 0:
        score = -score
    elif float(np.sum(score)) < 0:
        score = -score
    return score


def compute_tfjf(
    frames: np.ndarray,
    fs: int = 16000,
    n_mel: int = 22,
    n_mfcc: int = 11,
    n_fft: int = 512,
) -> Dict[str, np.ndarray]:
    """Compute TFJF-H and TFJF-M (Eqs. (3)-(7))."""
    E = compute_energy(frames)
    mfcc_mat = mfcc(frames, fs=fs, n_mel=n_mel, n_mfcc=n_mfcc, n_fft=n_fft)
    smfcc = _compress_mfcc_by_svd(mfcc_mat, E)
    whe, wme = weighted_energy(E)
    return {
        "energy": E,
        "mfcc": mfcc_mat,
        "smfcc": smfcc,
        "whe": whe,
        "wme": wme,
        "tfjf_h": smfcc * whe,
        "tfjf_m": smfcc * wme,
    }


# ---------------------------------------------------------------------------
# Embedding-frame selection
# ---------------------------------------------------------------------------
def select_embedding_frames(
    tfjf_h: np.ndarray, tfjf_m: np.ndarray, top_ratio: float = 0.2, mid_ratio: float = 0.5
) -> Dict[str, np.ndarray]:
    """Partition the frames into WEI1 / WEI2 / WEI3 (Sect. 3.2).

    * WEI1: top ``top_ratio`` of the frames ranked by TFJF-H (highest energy)
    * WEI2: top ``mid_ratio`` of the *remaining* frames ranked by TFJF-M
    * WEI3: everything else
    """
    n = len(tfjf_h)
    order_h = np.argsort(-tfjf_h, kind="stable")
    n1 = int(np.ceil(top_ratio * n))
    wei1 = np.sort(order_h[:n1])

    order_m = np.argsort(-tfjf_m, kind="stable")
    mask = np.ones(n, dtype=bool)
    mask[wei1] = False
    remaining = order_m[mask[order_m]]
    n2 = int(np.ceil(mid_ratio * len(remaining)))
    wei2 = np.sort(remaining[:n2])
    wei3 = np.sort(remaining[n2:])
    return {"wei1": wei1, "wei2": wei2, "wei3": wei3}


# ---------------------------------------------------------------------------
# SSVR
# ---------------------------------------------------------------------------
def split_frame(frame: np.ndarray, j: int) -> Tuple[np.ndarray, np.ndarray]:
    """Split one frame into two sub-segments according to Eq. (8).

    The frame is cut into ``c = lf / j`` consecutive blocks of ``j`` samples;
    the odd-numbered blocks form ``x1`` and the even-numbered blocks form
    ``x2``.  This reproduces every special case listed in the paper:

    * ``j = 1``    -> ``x1`` = odd samples, ``x2`` = even samples
    * ``j = lf/2`` -> ``x1`` = first half, ``x2`` = second half
    """
    frame = np.asarray(frame, dtype=float)
    lf = len(frame)
    if j <= 0 or lf % j != 0:
        raise ValueError(f"sampling interval j={j} must divide the frame length {lf}")
    c = lf // j
    blocks = frame.reshape(c, j)
    x1 = blocks[0::2].reshape(-1)
    x2 = blocks[1::2].reshape(-1)
    if len(x1) != len(x2):  # odd number of blocks: pad the shorter one
        m = min(len(x1), len(x2))
        x1, x2 = x1[:m], x2[:m]
    return x1, x2


def ssvr_of_frame(
    frame: np.ndarray, j: int, dtcwt: DTCWT
) -> Tuple[float, float, float]:
    """Return ``(SSVR, Lambda1, Lambda2)`` for one frame.

    Steps 2-3 of Sect. 3.1.2: 3-level DTCWT on both sub-segments, take the
    *real* part of the complex approximation, its SVD yields a single
    singular value (the 2-norm), and ``SSVR = Lambda1 / Lambda2``.
    """
    x1, x2 = split_frame(frame, j)
    a1r = dtcwt.real_approx(x1)
    a2r = dtcwt.real_approx(x2)
    lam1 = float(np.linalg.norm(a1r))
    lam2 = float(np.linalg.norm(a2r))
    ssvr = lam1 / lam2 if lam2 > 0 else 1.0
    return ssvr, lam1, lam2


def compute_ssvr(frames: np.ndarray, j: int, dtcwt: DTCWT) -> np.ndarray:
    """SSVR vector for all frames (Eq. (10))."""
    out = np.empty(len(frames), dtype=float)
    for i, fr in enumerate(frames):
        out[i] = ssvr_of_frame(fr, j, dtcwt)[0]
    return out
