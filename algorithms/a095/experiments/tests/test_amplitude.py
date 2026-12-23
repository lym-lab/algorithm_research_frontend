import unittest

import numpy as np

from a095_experiments.amplitude import (
    CEILING,
    _raw_method,
    apply_control,
    lookahead_limiter,
)
from a095_experiments.methods import Method


SR = 16000


def _spiky_wave(peak: float = 2.5) -> np.ndarray:
    rng = np.random.default_rng(0)
    wave = 0.1 * rng.standard_normal(SR // 2)
    wave[1000] = peak
    wave[3000] = -peak
    return wave


class LookaheadLimiterTest(unittest.TestCase):
    def test_ceiling_is_never_exceeded(self):
        wave = _spiky_wave()
        out, gain = lookahead_limiter(wave, SR)
        self.assertLessEqual(float(np.max(np.abs(out))), CEILING + 1e-9)
        self.assertLessEqual(float(np.max(gain)), 1.0 + 1e-9)

    def test_quiet_signal_passes_unchanged(self):
        wave = 0.2 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR)
        out, gain = lookahead_limiter(wave, SR)
        np.testing.assert_allclose(out, wave, atol=1e-6)
        np.testing.assert_allclose(gain, 1.0, atol=1e-6)


class ApplyControlTest(unittest.TestCase):
    def test_peak_norm_scales_only_when_needed(self):
        hot = np.array([0.0, 2.0, -1.0], dtype=np.float64)
        out, info = apply_control("peak_norm", hot, SR, None, None)
        self.assertAlmostEqual(abs(float(np.max(np.abs(out)))), CEILING, places=5)
        self.assertAlmostEqual(info["gain_applied"], CEILING / 2.0, places=6)

        quiet = np.array([0.0, 0.5, -0.25], dtype=np.float64)
        out, info = apply_control("peak_norm", quiet, SR, None, None)
        np.testing.assert_allclose(out, quiet)
        self.assertEqual(info["gain_applied"], 1.0)

    def test_clamp_full_is_hard_clip(self):
        wave = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
        out, _ = apply_control("clamp_full", wave, SR, None, None)
        np.testing.assert_allclose(out, [-1.0, -0.5, 0.0, 0.5, 1.0])

    def test_loudness_peak_matches_source_when_peak_allows(self):
        wave = _spiky_wave(peak=2.0)
        # Output is 10 dB louder than source, so gain should be about -10 dB.
        out, info = apply_control("loudness_peak", wave, SR, -20.0, -10.0)
        self.assertAlmostEqual(info["gain_applied"], 10 ** (-0.5), places=6)
        self.assertAlmostEqual(info["gain_applied"], info["loudness_gain"])
        self.assertLessEqual(float(np.max(np.abs(out))), CEILING + 1e-9)

    def test_loudness_peak_caps_gain_for_extreme_peaks(self):
        wave = _spiky_wave(peak=5.0)
        out, info = apply_control("loudness_peak", wave, SR, -20.0, -10.0)
        self.assertAlmostEqual(info["gain_applied"], CEILING / 5.0, places=6)
        self.assertLess(info["gain_applied"], info["loudness_gain"])
        self.assertLessEqual(float(np.max(np.abs(out))), CEILING + 1e-7)

    def test_loudness_controls_require_lufs(self):
        wave = _spiky_wave()
        for name in ("loudness_match", "loudness_peak", "loudness_limiter"):
            with self.assertRaises(RuntimeError):
                apply_control(name, wave, SR, None, -10.0)

    def test_unknown_control_rejected(self):
        with self.assertRaises(ValueError):
            apply_control("compress", np.zeros(8), SR, None, None)


class RawMethodTest(unittest.TestCase):
    def test_raw_method_preserves_settings_and_disables_clamp(self):
        method = Method(id="smooth21", label="Smooth-21", kind="infer",
                        target="source", ar_target="random_pool",
                        projection_mode="smooth", smooth_kernel=21,
                        scale1=1.1, scale2=2.8)
        raw = _raw_method(method)
        self.assertEqual(raw.id, "smooth21_raw")
        self.assertFalse(raw.vocoder_clamp)
        self.assertEqual(raw.target, method.target)
        self.assertEqual(raw.ar_target, method.ar_target)
        self.assertEqual(raw.projection_mode, method.projection_mode)
        self.assertEqual(raw.smooth_kernel, method.smooth_kernel)
        self.assertEqual((raw.scale1, raw.scale2), (method.scale1, method.scale2))


if __name__ == "__main__":
    unittest.main()
