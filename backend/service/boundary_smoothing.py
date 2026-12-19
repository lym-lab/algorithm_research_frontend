"""Optional host-assisted post-processing for already embedded audio."""

import numpy as np


DEMO_SMOOTHING_MS = 1


def smooth_embedding_boundaries(host, marked, boundaries, sample_rate, *, milliseconds=DEMO_SMOOTHING_MS):
    """Taper the added jump at each boundary without moving any samples.

    Pass increasing frame endpoints, including the end of the embedded region.
    The final correction stays inside that region, leaving unused audio intact.
    Inputs are aligned float64 stereo arrays from a successful embedding.
    """
    output = marked.copy()
    width = round(sample_rate * milliseconds / 2000)
    taper = (1 - np.cos(np.linspace(0, np.pi, width))) / 2
    for boundary in boundaries:
        if boundary == len(marked):
            break
        added_jump = ((marked[boundary] - marked[boundary - 1])
                      - (host[boundary] - host[boundary - 1]))
        if boundary == boundaries[-1]:
            output[boundary - width:boundary] += taper[:, None] * added_jump
        else:
            correction = taper[:, None] * (added_jump / 2)
            output[boundary - width:boundary] += correction
            output[boundary:boundary + width] -= correction[::-1]
    return output
