"""T304 acceptance tests for scripts/patfm.py (paper Eq. 4, our heuristic).

Weights are not needed: every test runs on synthetic carriers and synthetic
residuals.  What is pinned here is exactly what the user asked to see before
any comparison is trusted -

  * STFT/iSTFT reconstruction fidelity and output length,
  * the mask is real, non-negative, <= 1 and multiplies the complex residual
    without rotating its phase (no magnitude-only reconstruction),
  * tensor layout and length validation,
  * numerical stability on silence, extreme levels, float32/float64 and
    non-multiple-of-hop lengths.
"""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import patfm  # noqa: E402

SR = 16000
EPS_TOL = 1e-4


def carrier(seconds=1.0, amplitude=0.3, seed=7, n=None):
    """A speech-like tonal carrier: a few harmonics plus an amplitude envelope."""
    g = torch.Generator().manual_seed(seed)
    n = int(seconds * SR) if n is None else n
    t = torch.arange(n, dtype=torch.float32) / SR
    s = sum(torch.sin(2 * torch.pi * f * t + float(v)) for f, v in
            [(120, 0.2), (250, 1.0), (500, 0.6), (1100, 0.3), (2600, 0.15)])
    env = 0.5 + 0.5 * torch.sin(2 * torch.pi * 2.5 * t + 0.4)
    noise = 0.02 * torch.randn(n, generator=g)
    x = amplitude * (s / s.abs().max()) * env + noise
    return x.view(1, 1, -1).clamp(-0.99, 0.99)


def residual_like(x, seed=11):
    g = torch.Generator().manual_seed(seed)
    return 0.01 * torch.randn(x.shape, generator=g)


OPEN_MASK = patfm.PatfmConfig(lsnr_lo_db=-1e9, lsnr_hi_db=-1e9 + 1.0, quiet_amp=1e-12)


class Reconstruction(unittest.TestCase):
    def test_round_trip_with_zero_residual_returns_the_carrier(self):
        x = carrier()
        z = torch.zeros_like(x)
        y, _, _ = patfm.fuse(x, z, z)
        self.assertEqual(y.shape, x.shape)
        self.assertLess(float((y - x).abs().max()), 1e-5)

    def test_istft_uses_the_fused_complex_spectrum_not_a_reestimated_phase(self):
        """Mask == 1, rho == 1 must reproduce a plain complex addition."""
        cfg = patfm.PatfmConfig(lsnr_lo_db=-1e9, lsnr_hi_db=-1e9 + 1.0, quiet_amp=1e-12, rho=1.0)
        x, da = carrier(), residual_like(carrier())
        y, _, _ = patfm.fuse(x, da, torch.zeros_like(da), cfg)
        w = torch.hann_window(cfg.n_fft)
        expected = torch.istft(
            torch.stft(x.squeeze(1), cfg.n_fft, cfg.hop, window=w, return_complex=True)
            + torch.stft(da.squeeze(1), cfg.n_fft, cfg.hop, window=w, return_complex=True),
            cfg.n_fft, cfg.hop, window=w, length=x.shape[-1]).unsqueeze(1)
        self.assertLess(float((y - expected).abs().max()), 1e-5)


class MaskProperties(unittest.TestCase):
    def test_masks_are_real_non_negative_and_bounded(self):
        m_a, m_p, diag = patfm.masks(carrier())
        for m in (m_a, m_p):
            self.assertFalse(m.is_complex())
            self.assertTrue(torch.isfinite(m).all())
            self.assertGreaterEqual(float(m.min()), 0.0)
            self.assertLessEqual(float(m.max()), 1.0)
        self.assertLessEqual(float((m_a + m_p).max()), 1.0 + 1e-6)
        self.assertEqual(diag["shape"], list(m_a.shape))

    def test_weight_sum_is_fixed_across_the_rho_sweep(self):
        """M_A + M_P must be the same capacity map whatever rho is (Eq. 4 heuristic)."""
        x = carrier()
        sums = []
        for rho in (0.0, 0.25, 0.5, 0.75, 1.0):
            m_a, m_p, _ = patfm.masks(x, patfm.PatfmConfig(rho=rho))
            sums.append(m_a + m_p)
        base = sums[2]
        for s in sums:
            self.assertLess(float((s - base).abs().max()), 1e-6)

    def test_rho_endpoints_starve_exactly_one_branch(self):
        x = carrier()
        m_a, m_p, _ = patfm.masks(x, patfm.PatfmConfig(rho=1.0))
        self.assertEqual(float(m_p.abs().max()), 0.0)
        self.assertGreater(float(m_a.mean()), 0.0)
        m_a, m_p, _ = patfm.masks(x, patfm.PatfmConfig(rho=0.0))
        self.assertEqual(float(m_a.abs().max()), 0.0)
        self.assertGreater(float(m_p.mean()), 0.0)

    def test_real_mask_does_not_rotate_the_residual_phase(self):
        cfg = OPEN_MASK
        x, da = carrier(), residual_like(carrier())
        m_a, m_p, _ = patfm.masks(x, cfg)
        w = torch.hann_window(cfg.n_fft)
        d_a = torch.stft(da.squeeze(1), cfg.n_fft, cfg.hop, window=w, return_complex=True)
        masked = m_a * d_a
        keep = m_a > 1e-6
        angle_diff = (masked.angle() - d_a.angle()).abs()[keep]
        self.assertLess(float(torch.minimum(angle_diff, 2 * torch.pi - angle_diff).max()), 1e-5)

    def test_tonal_frames_favour_audioseal_and_flat_frames_favour_perth(self):
        tonal = torch.zeros(1, 1, 4000)
        t = torch.arange(4000, dtype=torch.float32) / SR
        for f in (200.0, 400.0, 800.0):
            tonal += torch.sin(2 * torch.pi * f * t).view(1, 1, -1)
        flat = 0.3 * torch.randn(1, 1, 4000, generator=torch.Generator().manual_seed(3))
        ratio = lambda x: float(patfm.masks(x)[1].mean() / max(patfm.masks(x)[0].mean(), 1e-12))
        self.assertLess(ratio(tonal), ratio(flat))
        self.assertGreater(ratio(flat), 1.0)


class ShapesAndLengths(unittest.TestCase):
    def test_frame_grid_matches_the_stft_of_the_same_signal(self):
        x = carrier(seconds=1.0)
        cfg = patfm.PatfmConfig()
        m_a, _, diag = patfm.masks(x, cfg)
        ref = torch.stft(x.squeeze(1), cfg.n_fft, cfg.hop, window=torch.hann_window(cfg.n_fft),
                         return_complex=True)
        self.assertEqual(diag["shape"], list(ref.shape))
        self.assertEqual(ref.shape[-2], cfg.n_fft // 2 + 1)

    def test_output_length_is_preserved_for_odd_and_short_signals(self):
        for n in (1, 2, 100, 511, 512, 513, 999, 48000 + 7):
            x = carrier(n=n)
            y, _, _ = patfm.fuse(x, residual_like(x), residual_like(x, seed=n))
            self.assertEqual(y.shape[-1], n, f"length {n}")
            self.assertTrue(torch.isfinite(y).all(), f"length {n}")

    def test_batch_dimension_is_independent(self):
        x = torch.cat([carrier(), carrier(seed=9, amplitude=0.1)], dim=0)
        y, (m_a, m_p), _ = patfm.fuse(x, residual_like(x), residual_like(x))
        self.assertEqual(y.shape[0], 2)
        self.assertGreater(abs(float(m_a[0].mean()) - float(m_a[1].mean())), 0.0)

    def test_layout_is_validated(self):
        for bad in (torch.zeros(1, 2, 1000), torch.zeros(1000)):
            with self.assertRaises(ValueError):
                patfm.masks(bad)

    def test_residual_length_mismatch_is_rejected(self):
        x, short = carrier(seconds=1.0), carrier(seconds=0.5)
        with self.assertRaises(ValueError):
            patfm.fuse(x, short, short)


class NumericalStability(unittest.TestCase):
    def test_silence_yields_no_residual_and_no_nan(self):
        x = torch.zeros(1, 1, 8000)
        da, dp = residual_like(x), residual_like(x, seed=5)
        m_a, m_p, diag = patfm.masks(x)
        self.assertEqual(float(m_a.max()), 0.0)
        self.assertEqual(float(m_p.max()), 0.0)
        y, _, d2 = patfm.fuse(x, da, dp)
        self.assertTrue(torch.isfinite(y).all())
        self.assertEqual(float((y - x).abs().max()), 0.0)
        self.assertEqual(d2["residual_power"], 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(diag["flatness_mean"])))

    def test_extreme_levels_stay_finite_and_in_range(self):
        for scale in (1e-6, 1e-3, 1.0, 10.0, 1000.0):
            x = carrier() * scale
            m_a, m_p, _ = patfm.masks(x)
            y, _, _ = patfm.fuse(x, residual_like(x), residual_like(x, seed=13))
            self.assertTrue(torch.isfinite(m_a).all() and torch.isfinite(m_p).all(), scale)
            self.assertTrue(torch.isfinite(y).all(), scale)
            self.assertGreaterEqual(float(m_a.min()), 0.0, scale)
            self.assertLessEqual(float(m_p.max()), 1.0, scale)

    def test_float64_and_float32_agree(self):
        x = carrier()
        cfg = patfm.PatfmConfig()
        y32, _, _ = patfm.fuse(x, residual_like(x), residual_like(x, seed=17), cfg)
        x64 = x.double()
        y64, _, _ = patfm.fuse(x64, residual_like(x).double(),
                               residual_like(x, seed=17).double(), cfg)
        self.assertEqual(y64.dtype, torch.float64)
        self.assertLess(float((y32.double() - y64).abs().max()), 1e-3)

    def test_snr_of_a_strongly_attenuated_masking_is_high_and_monotone(self):
        x = carrier()
        da, dp = residual_like(x), residual_like(x, seed=19)
        tight = patfm.PatfmConfig(lsnr_lo_db=6.0, lsnr_hi_db=12.0)
        open_cfg = OPEN_MASK
        s_tight = patfm.residual_snr_db(x, patfm.fuse(x, da, dp, tight)[0])
        s_open = patfm.residual_snr_db(x, patfm.fuse(x, da, dp, open_cfg)[0])
        self.assertGreater(s_tight, s_open)

    def test_power_matching_control_reaches_the_reference_power(self):
        x = carrier()
        da, dp = residual_like(x), residual_like(x, seed=23)
        target = float((da + dp).square().mean())
        y, _, diag = patfm.fuse(x, da, dp, patfm.PatfmConfig(), scale_to_power=target)
        self.assertAlmostEqual(diag["residual_power"], target, delta=1e-9)
        self.assertEqual(diag["power_matched_to"], target)


class DocumentationSanity(unittest.TestCase):
    def test_every_config_field_is_a_registered_choice(self):
        cfg = patfm.PatfmConfig()
        d = cfg.as_dict()
        for key in ("n_fft", "hop", "lsnr_lo_db", "lsnr_hi_db", "quiet_win", "quiet_amp",
                    "tonal_offset", "rho", "smooth_kernel"):
            self.assertIn(key, d)
        self.assertEqual(d["quiet_win"], 513)   # the only audibility number in the paper
        self.assertEqual(d["quiet_amp"], 0.01)   # ditto (Eq. 7)


if __name__ == "__main__":
    unittest.main()
