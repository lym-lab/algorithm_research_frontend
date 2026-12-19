"""DCT-II from paper equations (3)-(4) and its matching inverse.

The former implementation used scipy.fft dct/idct(type=2, norm="ortho").
Paper coefficients keep DC unchanged and scale every AC coefficient by sqrt(2).
The inverse removes that scaling before applying the orthonormal inverse.
Inputs are nonempty one-dimensional real frames or coefficient arrays.
"""
import numpy as np
from scipy.fft import dct, idct


def paper_dct(samples):
    """Return weights 1/sqrt(L) for DC and 2/sqrt(L) for AC."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("DCT input must be a nonempty one-dimensional array")
    coefficients = dct(samples, type=2, norm="ortho")
    coefficients[1:] *= np.sqrt(2.0)
    return coefficients


def paper_idct(coefficients):
    """Invert paper_dct without changing the supplied coefficient array."""
    coefficients = np.array(coefficients, dtype=np.float64, copy=True)
    if coefficients.ndim != 1 or coefficients.size == 0:
        raise ValueError("IDCT input must be a nonempty one-dimensional array")
    coefficients[1:] /= np.sqrt(2.0)
    return idct(coefficients, type=2, norm="ortho")
