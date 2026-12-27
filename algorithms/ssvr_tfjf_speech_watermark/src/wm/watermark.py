"""Watermark embedding and extraction (Sect. 3.3 / 3.4 of the paper).

    F. Xu, J. Li, X. Xu, "A Robust Watermarking Method for Speech Legitimacy
    Authentication Based on SSVR and TFJF", Circuits Syst Signal Process 45,
    1374-1401 (2026).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .dtcwt import DTCWT
from .features import (
    WatermarkConfig,
    compute_ssvr,
    compute_tfjf,
    frame_signal,
    select_embedding_frames,
    split_frame,
)

__all__ = ["EmbedResult", "embed_watermark", "extract_watermark", "embed_bits"]


@dataclass
class EmbedResult:
    """Everything the caller may want to inspect after embedding."""

    signal: np.ndarray
    bits: np.ndarray
    depths: np.ndarray
    ssvr_before: np.ndarray
    ssvr_after: np.ndarray
    groups: Dict[str, np.ndarray]
    payload_capacity_bps: float
    recon_mode: str

    def summary(self) -> Dict:
        return {
            "n_bits": int(len(self.bits)),
            "n_frames": int(len(self.depths)),
            "depth_histogram": {
                "0.2": int(np.sum(np.isclose(self.depths, 0.2))),
                "0.3": int(np.sum(np.isclose(self.depths, 0.3))),
                "0.4": int(np.sum(np.isclose(self.depths, 0.4))),
            },
            "ssvr_mean_before": float(np.mean(self.ssvr_before)),
            "ssvr_mean_after": float(np.mean(self.ssvr_after)),
            "payload_capacity_bps": self.payload_capacity_bps,
            "recon_mode": self.recon_mode,
        }


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _merge_frame(x1: np.ndarray, x2: np.ndarray, j: int, frame_len: int) -> np.ndarray:
    """Inverse of :func:`wm.features.split_frame`."""
    c = frame_len // j
    b1 = len(x1) // (c // 2 + (c % 2))
    b2 = len(x2) // (c // 2)
    blocks1 = x1[: b1 * (c // 2 + (c % 2))].reshape(-1, j)
    blocks2 = x2[: b2 * (c // 2)].reshape(-1, j)
    out = np.zeros((c, j), dtype=float)
    out[0::2] = blocks1[: len(out[0::2])]
    out[1::2] = blocks2[: len(out[1::2])]
    return out.reshape(-1)


def _modify_singular_values(
    ssvr: float, lam1: float, lam2: float, bit: int, d: float
) -> Tuple[float, float]:
    """Eqs. (13)-(18): the singular-value update for one frame.

    * bit 0 -> the ratio must satisfy ``SSVR' <= 1 - d``
    * bit 1 -> the ratio must satisfy ``SSVR' >  1 + d``
    """
    if bit == 0:
        if ssvr <= 1.0 - d:
            return lam1, lam2
        lam1p = (lam1 + lam2) * (1.0 - d) / (2.0 - d)
        lam2p = (lam1 + lam2) / (2.0 - d)
        return lam1p, lam2p
    if ssvr >= 1.0 + d:
        return lam1, lam2
    lam1p = (lam1 + lam2) * (1.0 + d) / (2.0 + d)
    lam2p = (lam1 + lam2) / (2.0 + d)
    return lam1p, lam2p


def _bits_to_payload(bits: np.ndarray, n_bits: int) -> np.ndarray:
    return np.asarray(bits, dtype=np.int8)[:n_bits]


def _random_bits(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=n, dtype=np.int8)


# ---------------------------------------------------------------------------
# embedding
# ---------------------------------------------------------------------------
def embed_watermark(
    audio: np.ndarray,
    cfg: WatermarkConfig,
    bits: Optional[np.ndarray] = None,
    dtcwt: Optional[DTCWT] = None,
    recon_mode: str = "paper",
    return_intermediate: bool = False,
) -> EmbedResult:
    """Embed ``bits`` into ``audio`` following the paper's algorithm.

    Parameters
    ----------
    audio:
        Carrier speech, mono, ``cfg.fs`` Hz.
    bits:
        Binary payload with at most ``cfg.n_bits`` entries.  Random bits are
        generated when omitted.
    recon_mode:
        ``"paper"``  -> literal Eq. (19) ``A'' = 2 A' - A`` (default).  With
        the half-sum synthesis of the dual-tree transform this cancels the
        one-half attenuation of the embedded modification, so the extracted
        SSVR equals the intended value.
        ``"direct"`` -> the naive variant ``A'' = A'``; it leaves the
        attenuation in place and is used for the ablation study.
    """
    audio = np.asarray(audio, dtype=float)
    dtcwt = dtcwt or DTCWT(cfg.dtcwt_levels)
    j = cfg.sampling_interval

    frames = frame_signal(audio, cfg.frame_len)
    n_frames = min(len(frames), cfg.n_bits)

    if bits is None:
        bits = _random_bits(n_frames, cfg.seed)
    bits = _bits_to_payload(bits, n_frames)

    # --- TFJF based frame classification (Sect. 3.2) ---------------------
    tfjf = compute_tfjf(
        frames,
        fs=cfg.fs,
        n_mel=cfg.n_mel,
        n_mfcc=cfg.n_mfcc,
        n_fft=cfg.n_fft,
    )
    groups = select_embedding_frames(
        tfjf["tfjf_h"], tfjf["tfjf_m"], cfg.top_ratio, cfg.mid_ratio
    )

    depths = np.full(n_frames, cfg.resolved_depth(), dtype=float)
    if cfg.embed_depth is None:
        depths[groups["wei1"]] = cfg.depth_high
        depths[groups["wei2"]] = cfg.depth_mid
        depths[groups["wei3"]] = cfg.depth_low
    depths = depths[:n_frames]

    out_frames = np.zeros_like(frames)
    ssvr_before = np.zeros(n_frames)
    ssvr_after = np.zeros(n_frames)

    for i in range(n_frames):
        fr = frames[i]
        x1, x2 = split_frame(fr, j)
        cA1, cD1 = dtcwt.dwt(x1)
        cA2, cD2 = dtcwt.dwt(x2)

        a1r = np.real(cA1).astype(float)
        a2r = np.real(cA2).astype(float)
        a1i = np.imag(cA1).astype(float)
        a2i = np.imag(cA2).astype(float)
        lam1 = float(np.linalg.norm(a1r))
        lam2 = float(np.linalg.norm(a2r))
        ssvr = lam1 / lam2 if lam2 > 0 else 1.0
        ssvr_before[i] = ssvr

        d = float(depths[i])
        lam1p, lam2p = _modify_singular_values(ssvr, lam1, lam2, int(bits[i]), d)

        # inverse SVD with the *original* singular vectors: A' = (L'/L) * A
        s1 = lam1p / lam1 if lam1 > 0 else 1.0
        s2 = lam2p / lam2 if lam2 > 0 else 1.0

        # The dual-tree synthesis is the half-sum of the two branch
        # syntheses, therefore the real-branch re-analysis of the rebuilt
        # frame is  E = (A'' + A) / 2  (the modification is attenuated to one
        # half — the behaviour described in the paper).  Eq. (19)
        # ``A'' = 2 A' - A`` cancels that attenuation exactly.
        if recon_mode == "paper":
            a1pp = (2.0 * s1 - 1.0) * a1r
            a2pp = (2.0 * s2 - 1.0) * a2r
        elif recon_mode == "direct":
            a1pp = s1 * a1r
            a2pp = s2 * a2r
        else:
            raise ValueError(f"unknown recon_mode {recon_mode!r}")

        ssvr_after[i] = (
            float(np.linalg.norm(0.5 * (a1pp + a1r))) / float(np.linalg.norm(0.5 * (a2pp + a2r)))
            if np.linalg.norm(0.5 * (a2pp + a2r)) > 0
            else 1.0
        )

        # rebuild the complex approximation with the *original* imaginary part
        cA1n = a1pp + 1j * a1i
        cA2n = a2pp + 1j * a2i
        y1 = dtcwt.idwt(cA1n, cD1)
        y2 = dtcwt.idwt(cA2n, cD2)
        out_frames[i] = _merge_frame(y1, y2, j, cfg.frame_len)

    watermarked = out_frames.reshape(-1)
    tail = audio[len(watermarked):]
    if len(tail):
        watermarked = np.concatenate([watermarked, tail])

    cap = cfg.fs / cfg.frame_len  # Eq. (21)
    return EmbedResult(
        signal=watermarked,
        bits=bits,
        depths=depths,
        ssvr_before=ssvr_before,
        ssvr_after=ssvr_after,
        groups=groups,
        payload_capacity_bps=float(cap),
        recon_mode=recon_mode,
    )


# ---------------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------------
def extract_watermark(
    audio: np.ndarray,
    cfg: WatermarkConfig,
    dtcwt: Optional[DTCWT] = None,
    n_bits: Optional[int] = None,
) -> Dict:
    """Blind extraction of the watermark bits (Sect. 3.4).

    The extraction rule (Eq. (20)) is a simple threshold on the SSVR of
    every frame: ``SSVR' > 1`` -> bit 1, otherwise bit 0.
    """
    audio = np.asarray(audio, dtype=float)
    dtcwt = dtcwt or DTCWT(cfg.dtcwt_levels)
    frames = frame_signal(audio, cfg.frame_len)
    if n_bits is not None:
        frames = frames[:n_bits]
    ssvr = compute_ssvr(frames, cfg.sampling_interval, dtcwt)
    bits = (ssvr > 1.0).astype(np.int8)
    return {"bits": bits, "ssvr": ssvr, "n_frames": len(frames)}
