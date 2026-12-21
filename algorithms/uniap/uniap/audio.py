"""Reference waveform utilities; no model or training implementation yet.

Inputs must use one consistent amplitude scale. These routines deliberately do
not normalize, resample or clip signals implicitly.
"""

import math


def tile_chunk(chunk, length, offset=0):
    """Repeat a chunk to length, starting at a circular sample offset."""
    if not chunk:
        raise ValueError("chunk must not be empty")
    if not isinstance(length, int) or length < 0:
        raise ValueError("length must be a nonnegative integer")
    if not isinstance(offset, int):
        raise ValueError("offset must be an integer")
    return [chunk[(i + offset) % len(chunk)] for i in range(length)]


def mix_chunk(speech, chunk, offset=0):
    """Add periodic noise without clipping or changing the speech amplitude."""
    noise = tile_chunk(chunk, len(speech), offset)
    return [x + n for x, n in zip(speech, noise)]


def character_error_rate(reference, hypothesis):
    """Levenshtein distance / reference length, with no text normalization.

    Spaces count as characters. The value may exceed 1. Empty references are
    rejected so callers must explicitly handle those samples in aggregation.
    """
    if not reference:
        raise ValueError("reference must not be empty")
    previous = list(range(len(hypothesis) + 1))
    for i, a in enumerate(reference, 1):
        current = [i]
        for j, b in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1] / len(reference)


def snr_db(clean, perturbed):
    """Energy SNR in dB, measured from actual output minus clean signal."""
    if len(clean) != len(perturbed) or not clean:
        raise ValueError("signals must have equal, nonzero lengths")
    signal = sum(float(x) ** 2 for x in clean)
    noise = sum((float(y) - float(x)) ** 2
                for x, y in zip(clean, perturbed))
    if signal == 0:
        raise ValueError("clean signal has zero energy")
    return math.inf if noise == 0 else 10 * math.log10(signal / noise)
