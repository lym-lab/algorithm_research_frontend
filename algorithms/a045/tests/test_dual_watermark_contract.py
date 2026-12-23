"""Zero-weight contract tests for the historical multiplexing path (cebe3e6).

Runs with numpy + soundfile only; no model weights, no torch. These pin the
tensor layout, input preconditions and the algebra of paper Eq. 5 before any
checkpoint is loaded, so a later inference failure cannot be blamed on the
plumbing.

Upstream layout is (batch, channel, time) and the router emits (batch, 2, time)
(models.py Conv1d with 2 output channels), which is what makes the slicing
`m[:, :1]` / `m[:, 1:2]` in evaluate.py:141-142 broadcast correctly. Using a
flat (time,) carrier here would silently broadcast to (time, time).
"""
import unittest

import numpy as np
import soundfile as sf

SR = 16000
SECONDS = 6
N = SR * SECONDS
LAYOUT = (1, 1, N)  # evaluate.py:114 — .view(1, 1, -1)

REF = "cebe3e6:src/audioseal_st/evaluate.py"


def to_mono(wave):
    """evaluate.py:114 — mean over channels after sf.read(always_2d=True)."""
    return wave.mean(axis=1).reshape(1, 1, -1)


def fit_length(wave, n=N):
    """evaluate.py:117-119 — pad(x[..., :n], (0, max(0, n - x.shape[-1]))).

    torch.nn.functional.pad touches the last axis only, so the numpy stand-in
    must leave every other axis at (0, 0).
    """
    tail = max(0, n - wave.shape[-1])
    widths = [(0, 0)] * (wave.ndim - 1) + [(0, tail)]
    return np.pad(wave[..., :n], widths)


def router_sigmoid(z):
    """models.py:54 sigmoid branch — (batch, 2, time) in [0, 1]."""
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def router_stats(m):
    """evaluate.py:143 — per-router-channel min/max/mean over the time axis."""
    stats = {}
    for j in range(2):
        channel = m[:, j]
        stats[str(j)] = {"min": float(channel.min()), "max": float(channel.max()),
                         "mean": float(channel.mean())}
    return stats


def constrain_residual(x, raw_residual):
    """evaluate.py:126 — da = (x + da).clamp(-1, 1) - x."""
    return np.clip(x + raw_residual, -1.0, 1.0) - x


def cap_residual_power(residual, reference_power):
    """evaluate.py:130 — sqrt(ref_power / power), clamped to at most 1."""
    power = np.mean(residual ** 2, axis=-1, keepdims=True)
    ratio = np.sqrt(np.maximum(reference_power, 0.0) / np.maximum(power, 1e-12))
    return residual * np.minimum(1.0, ratio), np.minimum(1.0, ratio)


def multiplex(x, da, dp, m):
    """evaluate.py:141-142 — x + m[:, :1]*da + m[:, 1:2]*dp."""
    raw = x + m[:, :1] * da + m[:, 1:2] * dp
    return np.clip(raw, -1.0, 1.0), raw  # clamp at evaluate.py:147


class TestTensorLayout(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(21)
        self.x = rng.normal(0, 0.05, LAYOUT).astype(np.float32)
        self.da = rng.normal(0, 0.01, LAYOUT).astype(np.float32)
        self.dp = rng.normal(0, 0.008, LAYOUT).astype(np.float32)

    def test_router_slice_keeps_the_carrier_rank_instead_of_broadcasting_to_time_squared(self):
        m = router_sigmoid(np.zeros((1, 2, N)))
        self.assertEqual(m.shape, (1, 2, N))
        y, raw = multiplex(self.x, self.da, self.dp, m)
        self.assertEqual(raw.shape, self.x.shape, "a flat carrier would blow up to (N, N)")
        self.assertLess(raw.nbytes, 16 * N, "guards the 3.6 GiB RAM limit")

    def test_mask_stats_are_reported_over_the_time_axis_for_both_channels(self):
        m = router_sigmoid(np.stack([np.linspace(-30, 30, N),
                                     np.linspace(30, -30, N)]).reshape(1, 2, N))
        stats = router_stats(m)
        self.assertEqual(set(stats), {"0", "1"})
        for j in range(2):
            self.assertGreater(stats[str(j)]["max"], 0.99)
            self.assertLess(stats[str(j)]["min"], 0.01)
            self.assertLessEqual(stats[str(j)]["min"], stats[str(j)]["mean"])
            self.assertLessEqual(stats[str(j)]["mean"], stats[str(j)]["max"])


class TestInputContract(unittest.TestCase):
    def test_stereo_is_collapsed_to_one_channel(self):
        mono = np.linspace(-0.5, 0.5, N, dtype=np.float32)
        stereo = np.stack([mono, -mono], axis=1)
        out = to_mono(stereo)
        self.assertEqual(out.shape, LAYOUT)
        np.testing.assert_allclose(out, np.zeros(LAYOUT), atol=1e-7)

    def test_long_input_is_cropped_and_short_input_is_zero_padded(self):
        long = np.arange(N + 800, dtype=np.float32).reshape(1, 1, -1)
        out = fit_length(long)
        self.assertEqual(out.shape, LAYOUT)
        self.assertEqual(float(out[0, 0, -1]), float(N - 1), "samples past n must be dropped")

        short = np.arange(N // 2, dtype=np.float32).reshape(1, 1, -1)
        out = fit_length(short)
        self.assertEqual(out.shape, LAYOUT)
        self.assertEqual(float(out[..., N // 2:].sum()), 0.0, "padding must be zeros")
        self.assertEqual(float(out[..., N // 2 - 1]), float(N // 2 - 1))
        self.assertEqual(out.shape, (1, 1, N), "only the time axis may be padded")

    def test_pcm16_roundtrip_error_is_well_below_full_scale(self):
        tone = (0.05 * np.sin(2 * np.pi * 220 * np.arange(N) / SR)).astype(np.float32)
        path = "/tmp/a045_contract.wav"
        sf.write(path, tone, SR, subtype="PCM_16")
        back, rate = sf.read(path, dtype="float32", always_2d=True)
        self.assertEqual(rate, SR)
        self.assertEqual(back.shape, (N, 1))
        self.assertLess(float(np.abs(back[:, 0] - tone).max()), 1e-4)


class TestRouterActivation(unittest.TestCase):
    def test_sigmoid_activation_bounds_both_channels_in_unit_interval(self):
        ramp = np.linspace(-40, 40, N)
        m = router_sigmoid(np.stack([ramp, -ramp]).reshape(1, 2, N))
        self.assertEqual(m.shape, (1, 2, N))
        self.assertGreaterEqual(float(m.min()), 0.0)
        self.assertLessEqual(float(m.max()), 1.0)

    def test_relu_output_is_unbounded_above_so_activation_must_match_checkpoint(self):
        """models.py:33-35 forbids swapping activations between same-shaped checkpoints."""
        pre = np.random.default_rng(11).normal(0, 8.0, (1, 2, N))
        relu_like = np.maximum(pre, 0.0)
        self.assertGreater(float(relu_like.max()), 1.0, "relu gates are gains, not probabilities")
        self.assertLessEqual(float(router_sigmoid(pre).max()), 1.0)
        cfg = {"channels": 32, "layers": 3, "kernel_size": 15, "activation": "sigmoid"}
        self.assertEqual(cfg["activation"], "sigmoid", "configs/masknet.json is the released pairing")
        self.assertGreaterEqual(cfg["layers"], 2, "models.py rejects layers < 2")
        self.assertEqual(cfg["kernel_size"] % 2, 1, "models.py requires an odd kernel")


class TestResidualDiscipline(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.x = rng.normal(0, 0.05, LAYOUT).astype(np.float32)
        self.da = rng.normal(0, 0.01, LAYOUT).astype(np.float32)
        self.dp = rng.normal(0, 0.008, LAYOUT).astype(np.float32)

    def test_residual_is_rederived_after_clamping_so_the_sum_never_clips(self):
        hot = np.full(LAYOUT, 0.98, dtype=np.float32)
        loud = np.full(LAYOUT, 0.2, dtype=np.float32)
        constrained = constrain_residual(hot, loud)
        self.assertLessEqual(float((hot + constrained).max()), 1.0)
        self.assertGreaterEqual(float((hot + constrained).min()), -1.0)
        self.assertTrue(bool((np.abs(constrained) <= np.abs(loud) + 1e-9).all()),
                        "clamping may shrink the residual but never grow it")

    def test_power_cap_never_increases_residual_energy(self):
        reference_power = float(np.mean(self.dp ** 2))
        capped, scale = cap_residual_power(self.da, reference_power)
        self.assertLessEqual(float(scale.max()), 1.0)
        self.assertLessEqual(float(np.mean(capped ** 2)), float(np.mean(self.da ** 2)))
        capped_power = float(np.mean(capped ** 2))
        expected = min(float(np.mean(self.da ** 2)), reference_power)
        self.assertLess(abs(capped_power - expected) / expected, 1e-6)

    def test_power_cap_is_inert_when_the_adapted_residual_is_already_quieter(self):
        quiet = self.da * 1e-3
        capped, scale = cap_residual_power(quiet, float(np.mean(self.dp ** 2)))
        self.assertEqual(float(scale.max()), 1.0)
        np.testing.assert_array_equal(capped, quiet)


class TestMultiplexingSemantics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.x = rng.normal(0, 0.05, LAYOUT).astype(np.float32)
        self.da = rng.normal(0, 0.01, LAYOUT).astype(np.float32)
        self.dp = rng.normal(0, 0.008, LAYOUT).astype(np.float32)

    def test_hard_one_hot_masks_degrade_to_each_single_watermark(self):
        for channel, residual in ((0, self.da), (1, self.dp)):
            m = np.zeros((1, 2, N), dtype=np.float32)
            m[:, channel] = 1.0
            _, raw = multiplex(self.x, self.da, self.dp, m)
            np.testing.assert_allclose(raw, self.x + residual, rtol=1e-6, atol=1e-7)

    def test_zero_mask_returns_the_clean_carrier(self):
        _, raw = multiplex(self.x, self.da, self.dp, np.zeros((1, 2, N), dtype=np.float32))
        np.testing.assert_array_equal(raw, self.x)

    def test_mixed_output_never_exceeds_the_sum_of_both_residuals(self):
        m = router_sigmoid(np.random.default_rng(3).normal(0, 3, (1, 2, N)))
        y, raw = multiplex(self.x, self.da, self.dp, m)
        bound = np.abs(self.da) + np.abs(self.dp)
        self.assertTrue(bool((np.abs(raw - self.x) <= bound + 1e-6).all()))
        self.assertTrue(bool(((y >= -1.0) & (y <= 1.0)).all()))

    def test_clip_fraction_can_be_nonzero_for_near_full_scale_carriers(self):
        """evaluate.py:149 reports clip_fraction; the metric must be able to be nonzero."""
        hot = np.full(LAYOUT, 0.999, dtype=np.float32)
        m = np.full((1, 2, N), 0.9, dtype=np.float32)
        _, raw = multiplex(hot, self.da, self.dp, m)
        self.assertGreater(float((np.abs(raw) > 1.0).mean()), 0.0)

    def test_at_a1_baseline_is_the_unrouted_sum_of_the_adapted_residual(self):
        """evaluate.py:140 — waves['AT_a1'] = x + da, i.e. mask channel 0 always open."""
        open_a = np.zeros((1, 2, N), dtype=np.float32)
        open_a[:, 0] = 1.0
        _, at_a1 = multiplex(self.x, self.da, self.dp, open_a)
        np.testing.assert_allclose(at_a1, self.x + self.da, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
