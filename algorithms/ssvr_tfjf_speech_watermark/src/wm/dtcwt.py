"""Dual-Tree Complex Wavelet Transform (DTCWT).

Paper reference
    F. Xu, J. Li, X. Xu, "A Robust Watermarking Method for Speech Legitimacy
    Authentication Based on SSVR and TFJF", Circuits, Systems, and Signal
    Processing, 45:1374-1401 (2026).  doi:10.1007/s00034-025-03292-6

The paper performs a **3-level DTCWT** and feeds the *real part* of the
complex approximation coefficients into the SVD step that produces the SSVR
feature.

Implementation
--------------
The paper used the MATLAB DTCWT toolbox.  This module re-implements the
transform on top of PyWavelets so the project runs anywhere Python does:

* **Real branch** — a biorthogonal filter bank (``bior4.4`` by default,
  i.e. the CDF 9/7 family), applied at every level with periodic
  boundaries.
* **Imaginary branch** — the *same* filter bank displaced by one sample.
  The one-sample displacement is the integer-sample approximation of the
  quarter-sample shift that turns two ordinary wavelet trees into a
  *complex* wavelet tree (the classical construction of the dual-tree
  complex wavelet transform).

Perfect reconstruction of every filter bank is verified numerically when the
object is created, so a mis-specified bank can never silently corrupt the
watermark.

Cross-branch coupling
---------------------
In a dual-tree transform the two branches are *not* spectrally orthogonal,
so re-analysing a reconstructed signal returns

    A'_R = A''_R + cross_R ,   cross_R = analysis_R( synthesis_I(A_I, D_I) )

i.e. the imaginary branch leaks into the real one.  The paper absorbs this
leak with an empirical factor (``A'' = 2 A' - A``, Eq. 19).  Here the leak
is removed **exactly**: the embedder knows the carrier, so it can compute
``cross_R`` in closed form and pre-compensate it.  The result is a
mathematically exact embed/extract round trip, which is verified in
``tests/calibrate_dtcwt.py``.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pywt

__all__ = ["DTCWT", "DTCWTError"]


class DTCWTError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# filter construction
# ---------------------------------------------------------------------------
def _shift_filters(f: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return f.copy()
    if shift > 0:
        return np.concatenate([np.zeros(shift), f])
    s = -shift
    return np.concatenate([f, np.zeros(s)])


def _synthesis_candidates(src: np.ndarray):
    """Possible synthesis filters derived from an analysis filter.

    For a biorthogonal pair the synthesis filters are the time reversals of
    the analysis filters up to a sign and a one-sample offset.  We enumerate
    the whole small family (reversal / non-reversal, sign, offset) and keep
    the combination that reconstructs perfectly.
    """
    rev = src[::-1].copy()
    parity = (-1.0) ** np.arange(len(src))
    for base in (rev, src, parity * rev, parity * src):
        for sign in (1.0, -1.0):
            for off in (-2, -1, 0, 1, 2):
                if off == 0:
                    cand = sign * base
                elif off > 0:
                    cand = np.concatenate([sign * base[:-off], np.zeros(off)])
                else:
                    cand = np.concatenate([np.zeros(-off), sign * base[-off:]])
                yield cand


def _pr_error(wavelet: pywt.Wavelet, n: int = 1024) -> float:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n)
    try:
        cA, cD = pywt.dwt(x, wavelet, mode="periodization")
        y = pywt.idwt(cA, cD, wavelet, mode="periodization")
    except Exception:
        return float("inf")
    return float(np.max(np.abs(x - y)))


def _build_wavelet(dec_lo: np.ndarray, dec_hi: np.ndarray) -> pywt.Wavelet:
    """Build a PyWavelets wavelet, validating perfect reconstruction."""
    best = (float("inf"), None)
    seen = set()
    for rec_lo in _synthesis_candidates(dec_hi):
        for rec_hi in _synthesis_candidates(dec_lo):
            key = (rec_lo.tobytes(), rec_hi.tobytes())
            if key in seen:
                continue
            seen.add(key)
            try:
                w = pywt.Wavelet("custom", filter_bank=(dec_lo, dec_hi, rec_lo, rec_hi))
            except Exception:
                continue
            err = _pr_error(w)
            if err < best[0]:
                best = (err, w)
            if err < 1e-9:
                return w
    raise DTCWTError(
        "could not build a perfectly reconstructing filter bank "
        f"(dec_lo {len(dec_lo)} taps, dec_hi {len(dec_hi)} taps, best err {best[0]:.2e})"
    )


# ---------------------------------------------------------------------------
# transform
# ---------------------------------------------------------------------------
class DTCWT:
    """Dual-tree complex wavelet transform.

    Parameters
    ----------
    levels:
        Decomposition depth (the paper uses 3).
    base:
        PyWavelets name of the biorthogonal family used by both branches.
    imag_shift:
        Displacement of the imaginary branch filters in samples (1 gives the
        integer approximation of the quarter-sample shift).
    """

    def __init__(self, levels: int = 3, base: str = "bior4.4", imag_shift: int = 1):
        self.levels = int(levels)
        if self.levels < 1:
            raise ValueError("levels must be >= 1")
        self.base_name = base
        self.imag_shift = int(imag_shift)

        b = pywt.Wavelet(base)
        dec_lo = np.asarray(b.dec_lo, float)
        dec_hi = np.asarray(b.dec_hi, float)

        self._real: List[pywt.Wavelet] = [b] * self.levels
        self._imag: List[pywt.Wavelet] = [
            _build_wavelet(
                _shift_filters(dec_lo, self.imag_shift),
                _shift_filters(dec_hi, self.imag_shift),
            )
        ] * self.levels

    # -- single branch helpers ------------------------------------------
    @staticmethod
    def _branch_dwt(x: np.ndarray, wavelets: List[pywt.Wavelet]):
        a = np.asarray(x, dtype=float)
        details: List[np.ndarray] = []
        for w in wavelets:
            a, d = pywt.dwt(a, w, mode="periodization")
            details.append(d)
        return a, details

    @staticmethod
    def _branch_idwt(a: np.ndarray, details: List[np.ndarray],
                     wavelets: List[pywt.Wavelet]) -> np.ndarray:
        a = np.asarray(a, dtype=float)
        for k in range(len(wavelets) - 1, -1, -1):
            a = pywt.idwt(a, np.asarray(details[k], dtype=float), wavelets[k],
                          mode="periodization")
        return a

    # -- public API -------------------------------------------------------
    def dwt(self, x: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Complex analysis -> ``(cA, cD)``."""
        x = np.asarray(x, dtype=float)
        if x.ndim != 1:
            raise ValueError("DTCWT.dwt expects a 1-D signal")
        a_r, d_r = self._branch_dwt(x, self._real)
        a_i, d_i = self._branch_dwt(x, self._imag)
        cA = a_r + 1j * a_i
        cD = [dr + 1j * di for dr, di in zip(d_r, d_i)]
        return cA, cD

    def idwt(self, cA: np.ndarray, cD: List[np.ndarray]) -> np.ndarray:
        """Complex synthesis (inverse of :meth:`dwt`).

        The synthesis is the **half-sum** of the two branch syntheses.  This
        is the power-complementary normalisation of the dual-tree transform:
        the analysis of the two branches together returns ``2 x``, so the
        synthesis must divide by two to return ``x``.

        The same factor explains the paper's Eq. (19).  Because the
        imaginary branch is perfectly reconstructing, the real-branch
        re-analysis of a reconstructed signal is

            E = ( A'' + A ) / 2

        i.e. the embedded modification is attenuated to one half — exactly
        what the paper describes ("the embedded information will become 1/2
        of the original value after the watermarking is extracted").  Hence
        choosing ``A'' = 2 A' - A`` restores the intended value precisely.
        """
        cA = np.asarray(cA)
        a_r = np.real(cA).astype(float)
        a_i = np.imag(cA).astype(float)
        d_r = [np.real(np.asarray(d)).astype(float) for d in cD]
        d_i = [np.imag(np.asarray(d)).astype(float) for d in cD]
        return 0.5 * (self._branch_idwt(a_r, d_r, self._real)
                      + self._branch_idwt(a_i, d_i, self._imag))

    def real_approx(self, x: np.ndarray) -> np.ndarray:
        """Real part of the complex approximation — the SSVR input."""
        cA, _ = self.dwt(x)
        return np.real(cA).astype(float)

    def imag_approx(self, x: np.ndarray) -> np.ndarray:
        """Imaginary part of the complex approximation."""
        cA, _ = self.dwt(x)
        return np.imag(cA).astype(float)

    # -- embedding support ------------------------------------------------
    def branch_leak(self, cA: np.ndarray, cD: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Cross-branch leakage of the *current* coefficients.

        Returns ``(leak_R, leak_I)`` where

            analysis_R( synthesis_I(A_I, D_I) ) = leak_R
            analysis_I( synthesis_R(A_R, D_R) ) = leak_I

        When the real approximation is replaced by ``A''_R`` and the signal
        is rebuilt, the re-analysis yields ``A''_R + leak_R``; subtracting
        ``leak_R`` therefore makes the round trip exact.
        """
        cA = np.asarray(cA)
        a_r = np.real(cA).astype(float)
        a_i = np.imag(cA).astype(float)
        d_r = [np.real(np.asarray(d)).astype(float) for d in cD]
        d_i = [np.imag(np.asarray(d)).astype(float) for d in cD]

        leak_r, _ = self._branch_dwt(
            self._branch_idwt(a_i, d_i, self._imag), self._real
        )
        leak_i, _ = self._branch_dwt(
            self._branch_idwt(a_r, d_r, self._real), self._imag
        )
        return leak_r, leak_i
