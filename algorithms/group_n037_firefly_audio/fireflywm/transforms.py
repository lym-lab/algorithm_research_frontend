"""The combined 16-point orthonormal DCT-II and unnormalized Hartley transform."""

import numpy as np

SIZE = 16
indices = np.arange(SIZE)
dct = np.cos((np.pi / SIZE) * indices[:, None] * (indices + 0.5))
dct[0] *= np.sqrt(1 / SIZE)
dct[1:] *= np.sqrt(2 / SIZE)
hartley_phase = (2 * np.pi / SIZE) * indices[:, None] * indices
dht = np.cos(hartley_phase) + np.sin(hartley_phase)
FORWARD = dht @ dct
INVERSE = FORWARD.T / SIZE


def forward(subframes):
    """Transform row-wise subframes and reshape each one in MATLAB column order."""
    return (subframes @ FORWARD.T).reshape(-1, 4, 4).swapaxes(-1, -2)


def inverse(matrices):
    return matrices.swapaxes(-1, -2).reshape(-1, SIZE) @ INVERSE.T
