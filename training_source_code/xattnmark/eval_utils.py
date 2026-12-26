"""Active evaluation utilities: model adapters, bit encoding, ROC-AUC, and Youden threshold."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def int_to_bits(ids: np.ndarray, nbits: int) -> np.ndarray:
    ids = np.asarray(ids, dtype=np.int64)
    shifts = np.arange(nbits - 1, -1, -1)
    return ((ids[:, None] >> shifts[None, :]) & 1).astype(np.int64)


class XAttnMarkAdapter:
    def __init__(self, model, device: str = "cuda"):
        self.model = model.to(device).eval()
        self.device = device
        self.seg = model.cfg.segment_samples
        self.nbits = model.cfg.nbits

    @torch.no_grad()
    def embed(self, x5: torch.Tensor, msgs: torch.Tensor) -> torch.Tensor:
        """x5 [B, 1, n*T], msgs [B, K] -> watermarked x5."""
        B, _, T_all = x5.shape
        n = T_all // self.seg
        assert n * self.seg == T_all, (T_all, self.seg)
        xc = x5.reshape(B * n, 1, self.seg)
        mc = msgs.repeat_interleave(n, dim=0)
        wm, _ = self.model.generator.get_watermark(xc, mc)
        return x5 + wm.reshape(B, 1, T_all)

    @torch.no_grad()
    def detect(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, _, T = x.shape
        n = (T + self.seg - 1) // self.seg
        pad = n * self.seg - T
        if pad:
            x = F.pad(x, (0, pad))
        out = self.model.detector(x.reshape(B * n, 1, self.seg))
        det = out["detection_prob"].reshape(B, n).mean(dim=1)
        msg_logits = out["msg_logits"].reshape(B, n, self.nbits).mean(dim=1)
        return det, msg_logits


class AudioSealAdapter:
    """Direct 5s inference adapter for the official AudioSeal baseline."""

    def __init__(self, gen, det, device: str = "cuda", nbits: int = 16):
        self.gen = gen.to(device).eval()
        self.det = det.to(device).eval()
        self.device = device
        self.nbits = nbits

    @torch.no_grad()
    def embed(self, x5: torch.Tensor, msgs: torch.Tensor) -> torch.Tensor:
        wm, _ = self.gen.get_watermark(x5, msgs)
        return x5 + wm

    @torch.no_grad()
    def detect(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.det(x)
        return out["detection_prob"], out["msg_logits"]


def _as_np(x) -> np.ndarray:
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)


def roc_auc(pos_scores, neg_scores) -> float:
    """AUC via Mann-Whitney U (higher score => positive)."""
    pos = _as_np(pos_scores)
    neg = _as_np(neg_scores)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    all_scores = np.concatenate([pos, neg])
    order = np.argsort(all_scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = all_scores[order]
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    pos_ranks = ranks[: pos.size].sum()
    u = pos_ranks - pos.size * (pos.size + 1) / 2.0
    return float(u / (pos.size * neg.size))


def youden_threshold(pos_scores, neg_scores) -> Tuple[float, float, float]:
    """Threshold maximizing TPR - FPR. Returns (threshold, tpr, fpr)."""
    pos = _as_np(pos_scores)
    neg = _as_np(neg_scores)
    if pos.size == 0 or neg.size == 0:
        return 0.5, float("nan"), float("nan")
    cand = np.unique(np.concatenate([pos, neg]))
    mids = (cand[:-1] + cand[1:]) / 2.0 if cand.size > 1 else np.array([])
    thresholds = np.concatenate([[cand[0] - 1e-6], cand, mids])
    best_t, best_j, best_tpr, best_fpr = 0.5, -1.0, 0.0, 0.0
    for t in thresholds:
        tpr = float((pos >= t).mean())
        fpr = float((neg >= t).mean())
        j = tpr - fpr
        if j > best_j:
            best_j, best_t, best_tpr, best_fpr = j, float(t), tpr, fpr
    return best_t, best_tpr, best_fpr
