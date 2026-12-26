"""Initialize the coherent_fan detector upsampler and compute shared parameter hashes."""
import hashlib
import math

import torch

from .common import ARMS


def fingerprint(model, skip=None):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        if k != skip:
            h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def initialize(trainer, arm):
    if arm not in ARMS or trainer.step != 0:
        raise ValueError("Expected fresh trainer")
    model = trainer.model
    up = model.detector.encoder.reverse_convolution
    key = "detector.encoder.reverse_convolution.weight"
    w = up.weight
    if w.shape != (32, 32, 320) or up.kernel_size != up.stride or up.groups != 1:
        raise ValueError("Unexpected detector upsampler")
    before = fingerprint(model)
    size = w.norm()
    phase = w.mean(-1, keepdim=True).expand_as(w)
    w.copy_(phase * (size / phase.norm()))
    w.mul_(math.sqrt(up.out_channels * up.kernel_size[0] / up.in_channels))
    trainer.ema.state[key].copy_(w)
    if trainer.eval_model is not None:
        trainer.eval_model.load_state_dict(model.state_dict())
    return dict(
        arm=arm,
        before=before,
        after=fingerprint(model),
        aligned=False,
        ratio=float(w.norm() / size),
        spread=float(w.std(-1).mean()),
    )


def shared_hash(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        if k == "generator.W_M" or k.startswith(
            ("detector.W_", "detector.msg_linear.", "detector.embedding.")
        ):
            continue
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
