"""Implementation-comparison variants (report Sect. 3.5).

The faithful implementation of the paper lives in :mod:`wm.watermark`:
DTCWT + SVD singular values + Eq. (19) reconstruction, block splitting with
sampling interval ``j`` and TFJF-driven adaptive depths.

An earlier, simplified version of this project (written by a team-mate) used a
different pipeline.  Quoting that version's numbers next to ours would not be
meaningful, because the two used different carriers (synthetic speech-like
signal vs. THCHS-30) and different attack implementations.  This module
therefore re-implements the simplified pipeline *inside this project* as a set
of variants, each differing from the faithful implementation in one
well-defined place, so that all of them can be evaluated on the same
utterances, the same attacks and the same metrics
(``scripts/run_baseline_compare.py``).

Variant table
-------------
=============  ==========  =============  ==================  ==========  ================
name           transform   SSVR source    embedding            split       depths
=============  ==========  =============  ==================  ==========  ================
full           DTCWT       approx (SVD)   Eqs. (13)-(19)      block, j    TFJF WEI1/2/3
dwt_only       DWT db4     approx (SVD)   direct (no Eq. 19)  block, j    TFJF WEI1/2/3
scale_only     DTCWT       approx (SVD)   waveform scaling    block, j    TFJF WEI1/2/3
teammate_j1    none        waveform L2    waveform scaling    odd/even   energy quantile
teammate_j8    none        waveform L2    waveform scaling    block, j    energy quantile
=============  ==========  =============  ==================  ==========  ================

Notes
-----
* ``dwt_only`` swaps only the transform.  A real DWT is perfectly
  reconstructing, so Eq. (19) (which compensates the *half-sum* attenuation of
  the dual-tree synthesis) must **not** be applied here; the variant uses the
  direct reconstruction ``A'' = A'``.
* ``scale_only`` keeps the DTCWT measurement but embeds by scaling the two
  sub-segment waveforms, the rule used by the simplified version.
* ``teammate_j1`` reproduces the simplified version as written (odd/even
  split, i.e. ``j = 1``, waveform L2 norm as the "singular value", depths
  0.15 / 0.25 / 0.32 chosen by energy quartiles).  ``teammate_j8`` keeps that
  pipeline but uses this project's block split at ``j = 8``, which isolates the
  effect of the splitting rule.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pywt

from .dtcwt import DTCWT
from .features import (
    WatermarkConfig,
    compute_tfjf,
    frame_signal,
    select_embedding_frames,
    split_frame,
)
from .watermark import _merge_frame, _random_bits, embed_watermark, extract_watermark

__all__ = ["Variant", "VARIANTS", "DWTApprox", "embed_variant", "extract_variant"]


# ---------------------------------------------------------------------------
# real DWT exposing the DTCWT interface
# ---------------------------------------------------------------------------
class DWTApprox:
    """Real multi-level DWT with the :class:`wm.dtcwt.DTCWT` interface.

    Only ``dwt`` / ``idwt`` / ``real_approx`` are used by the embedder and the
    extractor, so the faithful pipeline can be re-run with a real wavelet by
    passing an instance of this class where a :class:`DTCWT` is expected.
    """

    def __init__(self, levels: int = 3, wavelet: str = "db4", mode: str = "periodization"):
        self.levels = int(levels)
        self.wavelet = wavelet
        self.mode = mode

    def dwt(self, x: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        coeffs = pywt.wavedec(np.asarray(x, dtype=float), self.wavelet,
                              level=self.levels, mode=self.mode)
        return np.asarray(coeffs[0], dtype=float), [np.asarray(c, dtype=float) for c in coeffs[1:]]

    def idwt(self, cA: np.ndarray, cD: List[np.ndarray]) -> np.ndarray:
        coeffs = [np.real(np.asarray(cA)).astype(float)] + [
            np.real(np.asarray(d)).astype(float) for d in cD
        ]
        y = pywt.waverec(coeffs, self.wavelet, mode=self.mode)
        n = len(coeffs[0]) * (2 ** self.levels)
        return np.asarray(y[:n], dtype=float)

    def real_approx(self, x: np.ndarray) -> np.ndarray:
        return self.dwt(x)[0]


# ---------------------------------------------------------------------------
# variant description
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Variant:
    name: str
    transform: str      # "dtcwt" | "dwt" | "none"
    ssvr_source: str    # "approx" | "waveform"
    embed: str          # "svd" | "waveform_scale"
    split: str          # "block" | "odd_even"
    depth_rule: str     # "tfjf" | "quantile"
    j: Optional[int] = None   # None -> cfg.sampling_interval
    label: str = ""

    def resolved_j(self, cfg: WatermarkConfig) -> int:
        return int(self.j if self.j is not None else cfg.sampling_interval)


VARIANTS: Dict[str, Variant] = {
    "full": Variant("full", "dtcwt", "approx", "svd", "block", "tfjf",
                    label="本项目完整实现（DTCWT + 式(19)）"),
    "dwt_only": Variant("dwt_only", "dwt", "approx", "svd", "block", "tfjf",
                        label="仅换变换域（DWT db4）"),
    "scale_only": Variant("scale_only", "dtcwt", "approx", "waveform_scale", "block", "tfjf",
                          label="仅换嵌入规则（波形缩放）"),
    "teammate_j1": Variant("teammate_j1", "none", "waveform", "waveform_scale", "odd_even",
                           "quantile", j=1, label="简化版原样（奇偶分段 j=1）"),
    "teammate_j8": Variant("teammate_j8", "none", "waveform", "waveform_scale", "block",
                           "quantile", j=8, label="简化版流水线 + 本项目 j=8 分段"),
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _make_transform(variant: Variant, cfg: WatermarkConfig):
    if variant.transform == "dtcwt":
        return DTCWT(cfg.dtcwt_levels)
    if variant.transform == "dwt":
        return DWTApprox(cfg.dtcwt_levels)
    return None


def _split(fr: np.ndarray, j: int, split: str) -> Tuple[np.ndarray, np.ndarray]:
    """Split one frame into the two sub-segments."""
    if split == "block":
        return split_frame(fr, j)
    if j <= 1:
        return fr[0::2], fr[1::2]
    half = len(fr) // 2
    return fr[:half], fr[half : 2 * half]


def _merge(y1: np.ndarray, y2: np.ndarray, j: int, frame_len: int, split: str) -> np.ndarray:
    if split == "block":
        return _merge_frame(y1, y2, j, frame_len)
    out = np.zeros(frame_len)
    out[0::2] = y1[: len(out[0::2])]
    out[1::2] = y2[: len(out[1::2])]
    return out


def _lam(x: np.ndarray, variant: Variant, transform) -> float:
    """The "singular value" of one sub-segment."""
    if variant.ssvr_source == "waveform":
        return float(np.linalg.norm(x))
    return float(np.linalg.norm(transform.real_approx(x)))


def _ssvr_of_frame(fr: np.ndarray, j: int, variant: Variant, transform) -> float:
    x1, x2 = _split(fr, j, variant.split)
    lam2 = _lam(x2, variant, transform)
    if lam2 <= 0:
        return 1.0
    return _lam(x1, variant, transform) / lam2


#: depths of the simplified version, indexed by frame class
#: (0 = silence, 1 = medium energy, 2 = high energy)
QUANTILE_DEPTHS = np.array([0.15, 0.25, 0.32], dtype=float)


def _depths(frames: np.ndarray, cfg: WatermarkConfig, variant: Variant) -> np.ndarray:
    if variant.depth_rule == "tfjf":
        tfjf = compute_tfjf(frames, cfg.fs, cfg.n_mel, cfg.n_mfcc, cfg.n_fft)
        groups = select_embedding_frames(tfjf["tfjf_h"], tfjf["tfjf_m"],
                                         cfg.top_ratio, cfg.mid_ratio)
        depths = np.full(len(frames), cfg.resolved_depth(), dtype=float)
        depths[groups["wei1"]] = cfg.depth_high
        depths[groups["wei2"]] = cfg.depth_mid
        depths[groups["wei3"]] = cfg.depth_low
        return depths

    energy = np.sum(frames ** 2, axis=1)
    q_low, q_high = np.quantile(energy, [0.25, 0.75])
    labels = np.zeros(len(energy), dtype=int)
    labels[energy > q_low] = 1
    labels[energy > q_high] = 2
    return QUANTILE_DEPTHS[labels]


# ---------------------------------------------------------------------------
# embedding / extraction
# ---------------------------------------------------------------------------
def embed_variant(audio: np.ndarray, cfg: WatermarkConfig, variant: Variant,
                  bits: Optional[np.ndarray] = None) -> Dict:
    """Embed a payload with the given variant.

    Returns ``{"signal", "bits", "depths", "n_frames", "j"}``.
    """
    audio = np.asarray(audio, dtype=float)
    j = variant.resolved_j(cfg)
    cfg_v = cfg if j == cfg.sampling_interval else replace(cfg, sampling_interval=j)

    if variant.embed == "svd":
        # identical code path to the project's own embedder
        transform = _make_transform(variant, cfg_v)
        recon = "paper" if variant.transform == "dtcwt" else "direct"
        res = embed_watermark(audio, cfg_v, bits=bits, dtcwt=transform, recon_mode=recon)
        return {
            "signal": res.signal,
            "bits": res.bits,
            "depths": res.depths,
            "n_frames": int(len(res.bits)),
            "j": j,
        }

    frames = frame_signal(audio, cfg_v.frame_len)
    n_frames = min(len(frames), cfg_v.n_bits)
    if bits is None:
        bits = _random_bits(n_frames, cfg_v.seed)
    bits = np.asarray(bits, dtype=np.int8)[:n_frames]
    depths = _depths(frames, cfg_v, variant)[:n_frames]

    out = np.zeros_like(frames)
    for i in range(n_frames):
        x1, x2 = _split(frames[i], j, variant.split)
        d = float(depths[i])
        if int(bits[i]) == 1:      # target SSVR > 1
            s1, s2 = 1.0 + d, 1.0 - 0.5 * d
        else:                      # target SSVR < 1
            s1, s2 = 1.0 - 0.5 * d, 1.0 + d
        out[i] = _merge(x1 * s1, x2 * s2, j, cfg_v.frame_len, variant.split)

    watermarked = out.reshape(-1)
    tail = audio[len(watermarked):]
    if len(tail):
        watermarked = np.concatenate([watermarked, tail])
    return {
        "signal": watermarked,
        "bits": bits,
        "depths": depths,
        "n_frames": int(n_frames),
        "j": j,
    }


def extract_variant(audio: np.ndarray, cfg: WatermarkConfig, variant: Variant,
                    n_bits: Optional[int] = None) -> Dict:
    """Blind extraction with the given variant.

    Returns ``{"bits", "ssvr", "n_frames"}``.
    """
    audio = np.asarray(audio, dtype=float)
    j = variant.resolved_j(cfg)
    cfg_v = cfg if j == cfg.sampling_interval else replace(cfg, sampling_interval=j)
    transform = _make_transform(variant, cfg_v)

    if variant.embed == "svd":
        det = extract_watermark(audio, cfg_v, dtcwt=transform, n_bits=n_bits)
        return {"bits": det["bits"], "ssvr": det["ssvr"], "n_frames": det["n_frames"]}

    frames = frame_signal(audio, cfg_v.frame_len)
    if n_bits is not None:
        frames = frames[:n_bits]
    ssvr = np.array([_ssvr_of_frame(fr, j, variant, transform) for fr in frames])
    return {"bits": (ssvr > 1.0).astype(np.int8), "ssvr": ssvr, "n_frames": len(frames)}
