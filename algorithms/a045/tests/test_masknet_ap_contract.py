"""Zero-weight contract tests for the A045 independent MaskNet(A,P) package.

No official weights are loaded.  These tests pin the public-paper algebra
(Eq.5-9), the router tensor contract, the deterministic split, and the
degeneration/statistics helpers before any Phase 0/1 run is trusted.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from masknet_ap.data import MANIFEST, build_split, load_wave_record  # noqa: E402
from masknet_ap.losses import (  # noqa: E402
    LossWeights, add_gaussian_noise, audio_presence_bce, compose_total,
    perth_confidence_loss, quiet_loss, reg_loss, waveform_mse,
)
from masknet_ap.model import MaskNetAP, RouterConfig, route  # noqa: E402
from masknet_ap.runtime import (  # noqa: E402
    bit_accuracy, mask_stats, paired_bootstrap_ci, snr_db,
    speaker_cluster_bootstrap_ci,
)


def make_router(seed: int = 123) -> MaskNetAP:
    torch.manual_seed(seed)
    return MaskNetAP(RouterConfig())


class RouterContract(unittest.TestCase):
    def test_shape_range_and_parameter_count(self):
        router = make_router()
        self.assertEqual(router.parameter_count, 11090)
        x = 0.3 * torch.randn(2, 1, 1024, generator=torch.Generator().manual_seed(7))
        masks = router(x)
        self.assertEqual(tuple(masks.shape), (2, 2, 1024))
        self.assertGreaterEqual(float(masks.min().detach()), 0.0)
        self.assertLessEqual(float(masks.max().detach()), 1.0)
        self.assertTrue(torch.isfinite(masks).all())

    def test_final_layer_is_registered_once_and_bias_is_zero(self):
        router = make_router()
        self.assertIs(router.out, router.layers[-1])
        self.assertEqual(len(router.state_dict()), 8)  # four Conv1d layers, weight+bias
        self.assertTrue(torch.equal(router.out.bias, torch.zeros_like(router.out.bias)))
        self.assertEqual(router.out.out_channels, 2)

    def test_output_length_matches_carrier(self):
        router = make_router()
        for length in (513, 514, 999):
            x = torch.zeros(1, 1, length)
            self.assertEqual(router(x).shape[-1], length)

    def test_invalid_configs_raise(self):
        with self.assertRaises(ValueError):
            RouterConfig(layers=1)
        with self.assertRaises(ValueError):
            RouterConfig(kernel_size=8)
        with self.assertRaises(ValueError):
            RouterConfig(activation="tanh")
        with self.assertRaises(ValueError):
            RouterConfig(channels=0)

    def test_invalid_carrier_shape_raises(self):
        router = make_router()
        with self.assertRaises(ValueError):
            router(torch.zeros(1, 2, 100))
        with self.assertRaises(ValueError):
            router(torch.zeros(100))

    def test_router_gradient_reaches_both_final_channels(self):
        router = make_router()
        x = 0.2 * torch.randn(1, 1, 4096, generator=torch.Generator().manual_seed(3))
        router(x).mean().backward()
        grad = router.out.weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad[0].square().sum()), 0.0)
        self.assertGreater(float(grad[1].square().sum()), 0.0)


class Eq5Routing(unittest.TestCase):
    def test_exact_algebra_without_clamp(self):
        x = torch.full((1, 1, 8), 0.10)
        da = torch.full_like(x, 0.02)
        dp = torch.full_like(x, -0.01)
        masks = torch.cat([torch.full_like(x, 0.25), torch.full_like(x, 0.75)], dim=1)
        y = route(x, da, dp, masks, clamp=False)
        expected = x + 0.25 * da + 0.75 * dp
        self.assertTrue(torch.allclose(y, expected, atol=1e-7))

    def test_clamp_limits_output(self):
        x = torch.full((1, 1, 8), 0.99)
        residual = torch.ones_like(x)
        masks = torch.ones(1, 2, 8)
        y = route(x, residual, residual, masks)
        self.assertTrue(torch.allclose(y, torch.ones_like(y)))
        self.assertTrue(torch.equal(y, y.clamp(-1.0, 1.0)))

    def test_shape_validation(self):
        x = torch.zeros(1, 1, 16)
        with self.assertRaises(ValueError):
            route(x, x, x, torch.zeros(1, 1, 16))
        with self.assertRaises(ValueError):
            route(x, torch.zeros(1, 1, 15), x, torch.zeros(1, 2, 16))


class LossFormulas(unittest.TestCase):
    def test_quiet_loss_silence_and_loud_regions(self):
        silence = torch.zeros(1, 1, 4096)
        masks = torch.ones(1, 2, 4096)
        self.assertAlmostEqual(float(quiet_loss(silence, masks)), 2.0, places=6)
        self.assertAlmostEqual(float(quiet_loss(silence, torch.zeros_like(masks))), 0.0, places=7)
        loud = torch.full((1, 1, 4096), 0.1)
        self.assertEqual(float(quiet_loss(loud, masks)), 0.0)
        mixed = torch.cat([torch.zeros(1, 1, 2048), loud[..., :2048]], dim=-1)
        value = float(quiet_loss(mixed, masks))
        self.assertGreater(value, 0.8)
        self.assertLess(value, 1.2)

    def test_quiet_loss_shape_validation(self):
        with self.assertRaises(ValueError):
            quiet_loss(torch.zeros(1, 1, 100), torch.zeros(1, 1, 100))

    def test_reg_loss_coefficients(self):
        masks = torch.cat([torch.full((1, 1, 100), 0.2), torch.full((1, 1, 100), 0.4)], dim=1)
        self.assertAlmostEqual(float(reg_loss(masks)), 0.001 * 0.2 + 0.1 * 0.4, places=7)

    def test_waveform_mse_normalisation(self):
        x = torch.full((1, 1, 100), 0.5)
        y = x + 0.05
        normalised, raw = waveform_mse(y, x, normalize=True)
        expected_raw = 0.05 ** 2
        self.assertAlmostEqual(float(raw), expected_raw, places=8)
        self.assertAlmostEqual(float(normalised), expected_raw / 0.25, places=6)

    def test_gaussian_noise_snr_and_determinism(self):
        y = torch.sin(torch.linspace(0, 40 * np.pi, 32000)).view(1, 1, -1) * 0.3
        noisy_a, scale_a = add_gaussian_noise(
            y, 20.0, generator=torch.Generator().manual_seed(11)
        )
        noisy_b, _ = add_gaussian_noise(
            y, 20.0, generator=torch.Generator().manual_seed(11)
        )
        self.assertTrue(torch.equal(noisy_a, noisy_b))
        measured = 10.0 * torch.log10(y.square().mean() / (noisy_a - y).square().mean())
        self.assertLess(abs(float(measured) - 20.0), 0.2)
        self.assertEqual(tuple(scale_a.shape), (1, 1, 1))
        self.assertTrue(noisy_a.requires_grad is False)

    def test_gaussian_noise_keeps_graph(self):
        y = torch.zeros(1, 1, 1000, requires_grad=True)
        noisy, _ = add_gaussian_noise(y, 20.0, generator=torch.Generator().manual_seed(1))
        noisy.mean().backward()
        self.assertIsNotNone(y.grad)

    def test_detection_losses(self):
        p = torch.tensor([[0.8]])
        self.assertAlmostEqual(float(audio_presence_bce(p)), -np.log(0.8), places=6)
        self.assertAlmostEqual(
            float(perth_confidence_loss(torch.tensor([0.2, 0.8]))), 0.5, places=7
        )
        self.assertAlmostEqual(
            float(perth_confidence_loss(torch.tensor([1.2, -0.2]))), 0.5, places=7
        )

    def test_compose_total(self):
        weights = LossWeights(lambda_a=1, lambda_p=2, lambda_w=3, lambda_q=4, lambda_r=5)
        total = compose_total(
            torch.tensor(1.0), torch.tensor(2.0), torch.tensor(3.0),
            torch.tensor(4.0), torch.tensor(5.0), weights,
        )
        self.assertAlmostEqual(float(total), 1 + 4 + 9 + 16 + 25, places=6)


class RuntimeStatistics(unittest.TestCase):
    def test_mask_stats_and_degeneracy_inputs(self):
        masks = torch.cat([
            torch.zeros(1, 1, 1000),
            torch.ones(1, 1, 1000),
        ], dim=1)
        stats = mask_stats(masks)
        self.assertAlmostEqual(stats["A"]["mean"], 0.0)
        self.assertAlmostEqual(stats["P"]["mean"], 1.0)
        self.assertEqual(stats["A"]["frac_lt_0.01"], 1.0)
        self.assertEqual(stats["P"]["frac_gt_0.99"], 1.0)
        self.assertIsNone(stats["A_vs_P"]["corr_mean"])
        self.assertAlmostEqual(stats["A_vs_P"]["mean_abs_diff"], 1.0)

    def test_snr_db_returns_none_for_identical_waveforms(self):
        x = torch.rand(1, 1, 100)
        self.assertIsNone(snr_db(x, x.clone()))
        y = x + 0.01 * torch.randn(1, 1, 100, generator=torch.Generator().manual_seed(2))
        value = snr_db(x, y)
        self.assertIsNotNone(value)
        self.assertTrue(np.isfinite(value))

    def test_bit_accuracy(self):
        message = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
        self.assertEqual(bit_accuracy(torch.tensor([[0.9, 0.1, 0.8, 0.2]]), message), 1.0)
        self.assertEqual(bit_accuracy(torch.tensor([[0.1, 0.9, 0.2, 0.8]]), message), 0.0)

    def test_bootstrap_helpers(self):
        self.assertEqual(paired_bootstrap_ci([]), [None, None])
        records = [
            {"speaker_id": 1, "value": 0.1},
            {"speaker_id": 1, "value": 0.2},
            {"speaker_id": 2, "value": 0.3},
        ]
        low, high = speaker_cluster_bootstrap_ci(records, "value")
        self.assertLessEqual(low, high)
        self.assertEqual(speaker_cluster_bootstrap_ci([], "value"), [None, None])


@unittest.skipUnless(MANIFEST.is_file(), "requires data/bench manifest (dataset not distributed)")
class SplitContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split = build_split()

    def test_counts_and_disjointness(self):
        split = self.split
        self.assertEqual(split["counts"]["train_speakers"], 20)
        self.assertEqual(split["counts"]["train_clips"], 200)
        self.assertEqual(split["counts"]["validation_speakers"], 4)
        self.assertEqual(split["counts"]["validation_clips"], 40)
        self.assertEqual(split["counts"]["calibration_speakers"], 6)
        self.assertEqual(split["counts"]["calibration_clips"], 60)
        self.assertEqual(split["counts"]["test_speakers_sealed"], 10)
        self.assertEqual(split["counts"]["test_positives_sealed"], 30)
        self.assertEqual(split["counts"]["test_negatives_sealed"], 100)
        speaker_sets = [set(split["speakers"][name]) for name in ("train", "validation", "calibration")]
        self.assertFalse(speaker_sets[0] & speaker_sets[1])
        self.assertFalse(speaker_sets[0] & speaker_sets[2])
        self.assertFalse(speaker_sets[1] & speaker_sets[2])
        self.assertFalse(set(split["test_sealed"]["speakers"]) & set().union(*speaker_sets))
        ids = {name: {r["id"] for r in split["splits"][name]}
               for name in ("train", "validation", "calibration")}
        self.assertFalse(ids["train"] & ids["validation"])
        self.assertFalse(ids["train"] & ids["calibration"])
        self.assertFalse(ids["validation"] & ids["calibration"])
        self.assertEqual(sum(len(v) for v in ids.values()), 300)
        self.assertFalse(split["test_sealed"]["used"])
        self.assertEqual(split["audit"]["wav_hashes_verified"], 300)

    def test_phase1_batch_is_fixed_and_disjoint(self):
        batch = self.split["phase1_batch"]
        self.assertEqual(len(batch), 4)
        self.assertEqual({r["gender"] for r in batch}, {"M", "F"})
        self.assertEqual(sum(r["gender"] == "F" for r in batch), 2)
        self.assertTrue(all(r["duration_sec"] >= 4.0 for r in batch))
        validation_ids = {r["id"] for r in self.split["splits"]["validation"]}
        calibration_ids = {r["id"] for r in self.split["splits"]["calibration"]}
        batch_ids = {r["id"] for r in batch}
        self.assertFalse(batch_ids & validation_ids)
        self.assertFalse(batch_ids & calibration_ids)
        self.assertEqual(len(batch_ids), 4)

    def test_crop_contract_and_test_guard(self):
        record = self.split["splits"]["validation"][0]
        x = load_wave_record(record, crop_seconds=4.0)
        self.assertEqual(tuple(x.shape), (1, 1, 64000))
        with self.assertRaises(RuntimeError):
            load_wave_record({"wav_relative_path": "test/forbidden.wav"}, crop_seconds=1.0)


if __name__ == "__main__":
    unittest.main()