"""Pack the paper's block-constant coefficient message (Eq. 9, s=2)."""

from math import isfinite
from struct import Struct

import numpy as np


BLOCK_SIZE = 2
COEFFICIENT_BITS = 5
LIMIT = 15
HEADER = Struct("<4sIIdd")
MAGIC = b"IOC1"
BIT_WEIGHTS = np.array([16, 8, 4, 2, 1], dtype=np.uint8)


def _validate_metadata(start_sample, epsilon, decay):
    if not 0 <= start_sample <= 0xFFFFFFFF:
        raise ValueError("Invalid start sample")
    if not isfinite(epsilon) or epsilon <= 0 or not isfinite(decay) or decay < 1:
        raise ValueError("Invalid perturbation scale or decay factor")


def encode_message(sample_units, start_sample, epsilon, decay):
    """Encode integer multiples of epsilon, rejecting lossy block averaging."""
    _validate_metadata(start_sample, epsilon, decay)
    units = np.asarray(sample_units)
    if units.ndim != 1 or not units.size or units.size % BLOCK_SIZE or units.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty array of complete integer blocks")
    blocks = units.reshape(-1, BLOCK_SIZE)
    if not np.all(blocks[:, 0] == blocks[:, 1]):
        raise ValueError("A nonconstant block cannot be reconstructed from its mean")
    coefficients = blocks[:, 0]
    if np.any(coefficients < -LIMIT) or np.any(coefficients > LIMIT):
        raise ValueError("A coefficient is outside the paper's five-bit range")
    words = coefficients.astype(np.int8) & 31
    bits = (words[:, None] & BIT_WEIGHTS) != 0
    return HEADER.pack(MAGIC, start_sample, len(words), epsilon, decay) + np.packbits(bits).tobytes()


def decode_message(packet):
    if len(packet) < HEADER.size:
        raise ValueError("Incomplete coefficient message")
    magic, start_sample, count, epsilon, decay = HEADER.unpack_from(packet)
    _validate_metadata(start_sample, epsilon, decay)
    bit_count = count * COEFFICIENT_BITS
    body = packet[HEADER.size:]
    if magic != MAGIC or not count or len(body) != (bit_count + 7) // 8:
        raise ValueError("Invalid coefficient message format or length")
    bits = np.unpackbits(np.frombuffer(body, dtype=np.uint8))
    if bits[bit_count:].any():
        raise ValueError("Invalid coefficient padding")
    words = (bits[:bit_count].reshape(-1, COEFFICIENT_BITS) @ BIT_WEIGHTS).astype(np.int8)
    if np.any(words == 16):
        raise ValueError("Reserved coefficient value")
    words[words > LIMIT] -= 32
    return np.repeat(words, BLOCK_SIZE), start_sample, epsilon, decay
