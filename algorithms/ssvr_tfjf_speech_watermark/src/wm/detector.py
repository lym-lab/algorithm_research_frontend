"""Learned decision layer (our extension to the paper's method).

The paper's extraction rule is a fixed threshold on the SSVR of every frame
(Eq. (20))::

    w'(i) = 1  iff  SSVR'(i) > 1

Under strong attacks the SSVR of a frame can drift across the threshold even
though the frame still carries the watermark, which is exactly the failure
mode the paper reports for the low-pass filter at small ``j`` (BER ~ 45 %).

This module trains a small classifier that replaces the fixed threshold with

    P(bit = 1 | features of the frame)

where the features are the *post-attack* quantities that are available to a
blind detector:

* the extracted SSVR of the frame,
* the distance of the SSVR to the decision boundary,
* the SSVR statistics of the neighbouring frames (the watermark is embedded
  in neighbouring frames as well, so the sequence carries redundancy),
* the frame energy and the TFJF values of the *received* signal.

The model is intentionally tiny (a 3-layer MLP, < 20 k parameters) so that it
trains in a couple of minutes on a single GPU — which is what the Huawei
Cloud voucher is used for.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

try:  # torch is optional: the classical threshold detector works without it
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    _HAS_TORCH = False
    nn = object  # type: ignore

__all__ = ["FrameFeatures", "extract_features", "MLPDecisionLayer", "ThresholdDetector"]


# ---------------------------------------------------------------------------
# feature extraction
# ---------------------------------------------------------------------------
def _moving_stats(x: np.ndarray, w: int = 5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rolling mean / std / neighbour difference of a 1-D sequence."""
    n = len(x)
    if n == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    k = max(1, w // 2)
    pad = np.pad(x, (k, k), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1)
    mean = win.mean(axis=1)[:n]
    std = win.std(axis=1)[:n]
    diff = np.zeros(n)
    if n > 1:
        diff[1:] = np.abs(np.diff(x))
    return mean, std, diff


def extract_features(ssvr: np.ndarray, energy: Optional[np.ndarray] = None) -> np.ndarray:
    """Build the per-frame feature matrix ``(n_frames, n_feat)``.

    Feature layout
        0  SSVR of the frame
        1  |SSVR - 1|                       (distance to the decision boundary)
        2  sign(SSVR - 1)
        3  rolling mean of SSVR (window 5)
        4  rolling std of SSVR
        5  |SSVR - rolling mean|
        6  neighbour difference
        7  frame energy (normalised), optional
    """
    ssvr = np.asarray(ssvr, dtype=float).ravel()
    n = len(ssvr)
    if n == 0:
        return np.zeros((0, 8), dtype=np.float32)
    mean, std, diff = _moving_stats(ssvr, 5)
    feats = [
        ssvr,
        np.abs(ssvr - 1.0),
        np.sign(ssvr - 1.0),
        mean,
        std,
        np.abs(ssvr - mean),
        diff,
    ]
    if energy is not None and len(energy) == n:
        e = np.asarray(energy, dtype=float).ravel()
        feats.append(e / (np.max(e) + 1e-9))
    else:
        feats.append(np.zeros(n))
    return np.column_stack(feats).astype(np.float32)


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
class ThresholdDetector:
    """The classical detector of the paper (Eq. (20))."""

    @staticmethod
    def decide(ssvr: np.ndarray) -> np.ndarray:
        return (np.asarray(ssvr) > 1.0).astype(np.int8)


if _HAS_TORCH:

    class MLPDecisionLayer(nn.Module):
        """Per-frame bit classifier."""

        def __init__(self, n_features: int = 8, hidden: int = 64):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_features, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1),
            )

        def forward(self, x):  # x: (B, n_features)
            return self.net(x).squeeze(-1)

    def train_decision_layer(
        features: np.ndarray,
        labels: np.ndarray,
        epochs: int = 30,
        batch_size: int = 256,
        lr: float = 1e-3,
        device: str = "cpu",
        val_split: float = 0.15,
        seed: int = 0,
    ):
        """Train the MLP decision layer.

        Returns ``(model, history)``.  ``history`` is a dict with the final
        training / validation loss and accuracy.
        """
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        x = torch.tensor(np.asarray(features, dtype=np.float32))
        y = torch.tensor(np.asarray(labels, dtype=np.float32))
        n = len(x)
        idx = rng.permutation(n)
        n_val = max(1, int(val_split * n))
        val_idx, tr_idx = idx[:n_val], idx[n_val:]
        xv, yv = x[val_idx].to(device), y[val_idx].to(device)
        xt, yt = x[tr_idx].to(device), y[tr_idx].to(device)

        model = MLPDecisionLayer(n_features=x.shape[1]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        lossf = nn.BCEWithLogitsLoss()

        history = {"loss": [], "val_loss": [], "acc": [], "val_acc": []}
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(xt), device=device)
            tot, nb = 0.0, 0
            for i in range(0, len(xt), batch_size):
                b = perm[i : i + batch_size]
                opt.zero_grad()
                out = model(xt[b])
                loss = lossf(out, yt[b])
                loss.backward()
                opt.step()
                tot += float(loss.item())
                nb += 1
            model.eval()
            with torch.no_grad():
                vout = model(xv)
                vloss = float(lossf(vout, yv).item())
                vacc = float(((vout > 0).float() == yv).float().mean().item())
                tout = model(xt)
                tacc = float(((tout > 0).float() == yt).float().mean().item())
            history["loss"].append(tot / max(nb, 1))
            history["val_loss"].append(vloss)
            history["acc"].append(tacc)
            history["val_acc"].append(vacc)
        return model, history

    def save_decision_layer(model, path: str) -> None:
        torch.save({"state_dict": model.state_dict(),
                    "n_features": model.net[0].in_features}, path)

    def load_decision_layer(path: str, device: str = "cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        model = MLPDecisionLayer(n_features=ck.get("n_features", 8)).to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        return model

    def predict_decision_layer(model, features: np.ndarray, device: str = "cpu") -> np.ndarray:
        with torch.no_grad():
            out = model(torch.tensor(np.asarray(features, dtype=np.float32)).to(device))
            return (out > 0).cpu().numpy().astype(np.int8)
