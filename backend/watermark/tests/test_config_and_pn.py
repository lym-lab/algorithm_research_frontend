"""A6-1 checks. Reference PN captured from default_rng on NumPy 2.5.4."""
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WatermarkConfig, calculate_capacity, InsufficientCapacityError
from watermark_codec import generate_pn, encrypt_watermark, decrypt_watermark

PN42 = "1010110111110000001010111100011111101000101110110001001101111101"
PN2026 = "1101011010100011111011100100001000111110001100010001111100111000"


def bitstring(values):
    return "".join(map(str, values))


class ConfigTests(unittest.TestCase):
    def test_defaults_and_rates(self):
        for rate, length, count in [(10, 4410, 599), (20, 2205, 299)]:
            with self.subTest(rate=rate):
                cfg = WatermarkConfig(embed_rate_bps=rate)
                self.assertEqual(cfg.frame_length(44100), length)
                self.assertEqual(cfg.coefficient_count(44100), count)
                self.assertEqual(cfg.sync_length, 16)
                self.assertEqual(cfg.block_length, 64)
                self.assertAlmostEqual(cfg.decision_threshold, 0.895)
        cfg = WatermarkConfig()
        self.assertEqual(cfg.pn_seed, 42)
        self.assertEqual(cfg.sync_code, "1101010110100011")
        self.assertEqual(cfg.payload_bits, 32)
        self.assertEqual(cfg.alpha_step, 0.1)
        with self.assertRaises(FrozenInstanceError):
            cfg.pn_seed = 2026

    def test_custom_payload_length_is_derived(self):
        self.assertEqual(WatermarkConfig(payload_bits=8).block_length, 40)

    def test_invalid_config(self):
        cases = {
            "embed_rate_bps": [True, 10.0, 0, 15, float("nan"), float("inf"), "10"],
            "pn_seed": [True, -1, 42.0, float("nan"), float("inf"), "42"],
            "payload_bits": [True, 0, -1, 32.0, float("inf"), "32"],
            "sync_code": [None, "", "1" * 15, "1" * 17, "x" * 16, 16],
            "gamma": [True, 0, -0.1, 1.1, 0.00001, float("nan"), float("inf"), "0.136"],
            "t0": [True, -1, 0.8, 1.1, float("nan"), float("inf")],
            "t1": [True, -0.1, 0.99, 1, float("nan"), float("-inf")],
            "alpha_step": [True, 0, -0.1, 1.1, float("nan"), float("inf")],
        }
        for field, values in cases.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        WatermarkConfig(**{field: value})

    def test_invalid_sample_rates(self):
        cfg = WatermarkConfig()
        for rate in [True, 44100.0, 0, -1, 48000, 22050, float("nan"), float("inf"), "44100"]:
            with self.subTest(rate=rate):
                for method in [cfg.frame_length, cfg.coefficient_count]:
                    with self.assertRaises(ValueError):
                        method(rate)


class CapacityTests(unittest.TestCase):
    def test_boundaries_both_rates(self):
        for rate in (10, 20):
            cfg = WatermarkConfig(embed_rate_bps=rate)
            length = cfg.frame_length(44100)
            for frames, repeats, bits, unused in [(63, 0, 0, 63), (64, 1, 64, 0), (65, 1, 64, 1)]:
                with self.subTest(rate=rate, frames=frames):
                    if repeats == 0:
                        with self.assertRaisesRegex(InsufficientCapacityError, "Insufficient capacity") as error:
                            calculate_capacity(frames * length, 44100, cfg)
                        result = error.exception.capacity
                    else:
                        result = calculate_capacity(frames * length, 44100, cfg)
                    self.assertEqual((result.repeat_count, result.embedded_bits, result.unused_frames),
                                     (repeats, bits, unused))
                    self.assertEqual(result.total_frames, frames)
                    self.assertEqual(result.sample_count, frames * length)
                    self.assertEqual(result.sample_rate, 44100)
                    self.assertEqual(result.frame_length, length)
                    self.assertEqual(result.block_length, 64)
                    self.assertEqual(result.tail_samples, 0)

    def test_tail_and_capacity_immutability(self):
        cfg = WatermarkConfig()
        result = calculate_capacity(64 * 4410 + 123, 44100, cfg)
        self.assertEqual(result.tail_samples, 123)
        self.assertEqual(result.total_frames, 64)
        with self.assertRaises(FrozenInstanceError):
            result.tail_samples = 0

    def test_255_frames_at_20bps(self):
        result = calculate_capacity(255 * 2205 + 1437, 44100, WatermarkConfig(embed_rate_bps=20))
        self.assertEqual((result.repeat_count, result.embedded_bits, result.unused_frames, result.tail_samples),
                         (3, 192, 63, 1437))

    def test_empty_audio_is_insufficient(self):
        with self.assertRaises(InsufficientCapacityError) as error:
            calculate_capacity(0, 44100, WatermarkConfig())
        self.assertEqual(error.exception.capacity.total_frames, 0)

    def test_invalid_capacity_inputs(self):
        for count in [True, -1, 1.0, float("inf"), float("nan"), "64", None]:
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    calculate_capacity(count, 44100, WatermarkConfig())
        with self.assertRaises(ValueError):
            calculate_capacity(300000, 48000, WatermarkConfig())
        with self.assertRaises(ValueError):
            calculate_capacity(300000, 44100, None)


class PNTests(unittest.TestCase):
    def test_fixed_reference_and_old_generator_compatibility(self):
        for seed, reference in [(42, PN42), (2026, PN2026)]:
            with self.subTest(seed=seed):
                actual = generate_pn(64, seed)
                self.assertEqual(bitstring(actual), reference)
                old = np.random.default_rng(seed).integers(0, 2, size=64, dtype=np.uint8)
                np.testing.assert_array_equal(actual, old)
        self.assertEqual(bitstring(generate_pn(24, 2026)), "110101101010001111101110")

    def test_repeatability_and_different_seeds(self):
        np.testing.assert_array_equal(generate_pn(64, 42), generate_pn(64, 42))
        self.assertFalse(np.array_equal(generate_pn(64, 42), generate_pn(64, 2026)))
        values = generate_pn(64, 42)
        self.assertEqual(values.dtype, np.uint8)
        self.assertTrue(np.all((values == 0) | (values == 1)))
        self.assertEqual(generate_pn(0, 42).size, 0)

    def test_global_random_state_is_untouched(self):
        before = np.random.get_state()
        generate_pn(64, 42)
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_encrypt_decrypt_interfaces(self):
        for sync, payload, seed in [("10110010", "01011010", 2026),
                                     ("1101010110100011", "01" * 16, 42)]:
            with self.subTest(seed=seed):
                encrypted = encrypt_watermark(sync, payload, seed)
                self.assertEqual(decrypt_watermark(encrypted, len(sync), seed), (True, payload))
        self.assertEqual(bitstring(encrypt_watermark("10110010", "01011010", 2026)),
                         "011001000001000110110100")

    def test_invalid_seed_and_length(self):
        for seed in [True, -1, 42.0, float("nan"), float("inf"), "42", None]:
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    generate_pn(64, seed)
        for length in [True, -1, 64.0, float("nan"), float("inf"), "64", None]:
            with self.subTest(length=length):
                with self.assertRaises(ValueError):
                    generate_pn(length, 42)


if __name__ == "__main__":
    unittest.main()
