"""Differentiable port of A48's selected spatial outputs.

Preserves all nine tied parameter arrays and the sparse per-site Dense128
interpretation. This is A's explicit architecture interpretation, not a fully
connected replacement. Uses actual 3x3 convolutions without the constant-tile
NumPy shortcut so gradients flow through every tied weight.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class A48Torch(nn.Module):
    def __init__(self, weights, activation="sgelu", eta=.5):
        super().__init__()
        shapes = [(9, 32), (32,), (3, 3, 32), (32,), (32, 64), (64,), (256, 2), (2,), (2, 1)]
        if len(weights) != 9 or any(tuple(w.shape) != shape for w, shape in zip(weights, shapes)):
            raise ValueError("Unexpected A48 parameter layout")
        if activation not in ("sgelu", "relu", "swish", "sigmoid", "tanh"):
            raise ValueError("Unsupported activation")
        self.activation, self.eta = activation, float(eta)
        self.arrays = nn.ParameterList([nn.Parameter(torch.tensor(w, dtype=torch.float32)) for w in weights])

    def act(self, x):
        if self.activation == "sgelu":
            if self.eta == .5:
                return F.gelu(x, approximate="none")
            return (self.eta * x) * (1 + torch.erf(x * np.float32(2 ** -.5)))
        return {"relu": F.relu, "swish": F.silu, "sigmoid": torch.sigmoid, "tanh": torch.tanh}[self.activation](x)

    def forward(self, blocks):
        if blocks.ndim != 4 or tuple(blocks.shape[1:]) != (1, 128, 128):
            raise ValueError("Expected NCHW A48 blocks")
        n = len(blocks)
        k, b, d, db, pw, pb, fc, fb, out = self.arrays
        halves = blocks[:, 0].reshape(n, 8, 16, 8, 16).permute(0, 1, 3, 2, 4)
        halves = halves.reshape(-1, 1, 16, 16)[:, :, 1:15, 1:15]
        halves = halves.contiguous(memory_format=torch.channels_last)
        conv = F.conv2d(halves, k.T.reshape(32, 1, 3, 3), b)
        pooled = F.max_pool2d(self.act(conv).abs(), 2)
        depthwise = F.conv2d(pooled, d.permute(2, 0, 1).unsqueeze(1), db, groups=32)
        pointwise = F.conv2d(depthwise, pw.T[:, :, None, None], pb)
        averaged = F.avg_pool2d(self.act(pointwise).abs(), 2)
        selected = averaged.permute(0, 2, 3, 1).reshape(n, 32, 2, 256)
        hidden = self.act(selected @ fc + fb)
        return ((hidden[:, :, 0] - hidden[:, :, 1]) @ out).reshape(n, 32)

    def export_arrays(self):
        return [w.detach().cpu().numpy().copy() for w in self.arrays]


def build_a48_model(seed=121, activation="sgelu", eta=.5):
    from .a48 import load_interface
    _, network, _, _ = load_interface()
    return A48Torch(network.init(seed), activation=activation, eta=eta)
