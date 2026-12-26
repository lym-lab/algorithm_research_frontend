"""Standalone inference loader. Inside an extracted EMA archive, run 'from infer import load'."""
import hashlib
import json
from pathlib import Path

import torch

if __package__:
    from .model import ModelConfig, XAttnMark
else:
    from model import ModelConfig, XAttnMark


def load(device="cpu", folder=None):
    folder = Path(folder) if folder else Path(__file__).resolve().parent
    meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    ck = folder / "ema.pt"
    if hashlib.sha256(ck.read_bytes()).hexdigest() != meta["ema_sha256"]:
        raise ValueError(ck)
    model = XAttnMark(ModelConfig.from_dict(meta["model"]))
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True), strict=True)
    return model.eval().to(device)
