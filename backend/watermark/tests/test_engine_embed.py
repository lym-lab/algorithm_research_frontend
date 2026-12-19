"""Engine validation and dispatch tests; mocked embedding is not WAV validation."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WatermarkConfig
from payload import build_repeated_watermark
import engine


class EngineEmbedTests(unittest.TestCase):
    def setUp(self):
        self.cfg = WatermarkConfig()
        self.length = self.cfg.frame_length(44100)
        self.audio = np.full((65 * self.length + 17, 2), 0.1, dtype=np.float64)
        self.original = self.audio.copy()
        self.bits = build_repeated_watermark("A1B2C3D4", 1, self.cfg)

    def run_mocked(self, **overrides):
        # rho before/after pairs independently encode each expected bit.
        correlations = [rho for bit in self.bits for rho in (0.9, 0.995 if bit == 0 else 0.79)]
        with ExitStack() as stack:
            zero = stack.enter_context(patch.object(engine, "embed_bit_zero", side_effect=lambda l, r, **kw: (l + 0.01, r + 0.01, 0.4)))
            one = stack.enter_context(patch.object(engine, "embed_bit_one", side_effect=lambda l, r, **kw: (l - 0.01, r - 0.01, 3)))
            stack.enter_context(patch.object(engine, "calculate_lcbc", side_effect=correlations))
            for name, value in overrides.items():
                stack.enter_context(patch.object(engine, name, value))
            result = engine.embed_watermark(self.audio, 44100, "a1b2c3d4", self.cfg)
        return result, zero, one

    def test_success_shape_dtype_copy_and_metadata(self):
        result, zero, one = self.run_mocked()
        self.assertTrue(result.ok, result.message)
        self.assertIsNone(result.error_code)
        self.assertEqual(result.audio.shape, self.audio.shape)
        self.assertEqual(result.audio.dtype, np.float64)
        self.assertFalse(np.shares_memory(result.audio, self.audio))
        np.testing.assert_array_equal(self.audio, self.original)
        meta = result.metadata
        expected = dict(sample_rate=44100, payload_hex="A1B2C3D4", embed_rate_bps=10,
                        gamma=.136, t0=.99, t1=.8, alpha_step=.1, pn_seed=42,
                        frame_length=4410, coefficient_count=599, total_frames=65,
                        block_length=64, repeat_count=1, embedded_bits=64,
                        unused_frames=1, tail_samples=17, successful_frames=64,
                        failed_frames=0, unattempted_frames=0)
        for key, value in expected.items():
            self.assertEqual(meta[key], value, key)
        self.assertEqual(meta["bit_zero_count"], zero.call_count)
        self.assertEqual(meta["bit_one_count"], one.call_count)
        self.assertEqual(zero.call_count + one.call_count, 64)
        self.assertAlmostEqual(meta["peak_before"], .1)
        self.assertAlmostEqual(meta["peak_after"], .11)
        for index, diagnostic in enumerate(meta["per_frame_diagnostics"]):
            self.assertEqual(diagnostic["frame_index"], index)
            self.assertEqual(diagnostic["embedded_bit"], int(self.bits[index]))
            self.assertTrue(diagnostic["success"])
            self.assertIsNone(diagnostic["failure_reason"])
            if self.bits[index] == 0:
                self.assertEqual(diagnostic["alpha"], .4)
            else:
                self.assertEqual(diagnostic["swap_count"], 3)

    def test_dispatch_kwargs_and_preserved_remainder(self):
        result, zero, one = self.run_mocked()
        self.assertGreater(zero.call_count, 0)
        self.assertGreater(one.call_count, 0)
        for call in zero.call_args_list:
            self.assertEqual(call.kwargs, dict(gamma=.136, T0=.99, delta_alpha=.1))
        for call in one.call_args_list:
            self.assertEqual(call.kwargs, dict(gamma=.136, T1=.8))
        for index, bit in enumerate(self.bits):
            expected = .11 if bit == 0 else .09
            np.testing.assert_allclose(result.audio[index*self.length:(index+1)*self.length], expected)
        np.testing.assert_array_equal(result.audio[64*self.length:65*self.length], self.original[64*self.length:65*self.length])
        np.testing.assert_array_equal(result.audio[65*self.length:], self.original[65*self.length:])

    def test_invalid_audio(self):
        for audio in [None, [[0., 0.]], np.zeros(10), np.zeros((10,1)), np.zeros((10,3)),
                      np.zeros((2,3,2)), np.zeros((0,2)), np.zeros((10,2), dtype=np.float32),
                      np.zeros((10,2), dtype=int), np.zeros((10,2), dtype=complex)]:
            with self.subTest(shape=getattr(audio, "shape", None)):
                result = engine.embed_watermark(audio, 44100, "A1B2C3D4", self.cfg)
                self.assertFalse(result.ok)
                self.assertIsNone(result.audio)
                self.assertEqual(result.error_code, "INVALID_ARGUMENT")

    def test_nonfinite_audio(self):
        for value in [float("nan"), float("inf"), float("-inf")]:
            audio = self.audio.copy()
            audio[0,0] = value
            self.assertEqual(engine.embed_watermark(audio, 44100, "A1B2C3D4", self.cfg).error_code, "INVALID_ARGUMENT")

    def test_invalid_rate_payload_config(self):
        for rate in [48000, 44101, True, 44100.0, None]:
            self.assertEqual(engine.embed_watermark(self.audio, rate, "A1B2C3D4", self.cfg).error_code, "INVALID_ARGUMENT")
        for payload in ["123", "0x12345678", None, "G1234567"]:
            self.assertEqual(engine.embed_watermark(self.audio, 44100, payload, self.cfg).error_code, "INVALID_ARGUMENT")
        for cfg in [None, WatermarkConfig(payload_bits=8)]:
            self.assertEqual(engine.embed_watermark(self.audio, 44100, "A1B2C3D4", cfg).error_code, "INVALID_ARGUMENT")

    def test_insufficient_capacity(self):
        with patch.object(engine, "build_repeated_watermark") as builder:
            result = engine.embed_watermark(self.audio[:63*self.length], 44100, "A1B2C3D4", self.cfg)
            builder.assert_not_called()
        self.assertEqual(result.error_code, "INSUFFICIENT_CAPACITY")
        self.assertIsNone(result.audio)
        self.assertEqual(result.metadata["repeat_count"], 0)
        self.assertEqual(result.metadata["unused_frames"], 63)

    def test_generation_length_and_value_failure(self):
        for bits in [np.zeros(63,dtype=np.uint8), np.full(64,2,dtype=np.uint8)]:
            with patch.object(engine, "build_repeated_watermark", return_value=bits) as builder:
                result = engine.embed_watermark(self.audio,44100,"A1B2C3D4",self.cfg)
                builder.assert_called_once_with("A1B2C3D4",1,self.cfg)
            self.assertEqual(result.error_code,"WATERMARK_BUILD_FAILED")
            self.assertIsNone(result.audio)

    def test_failure_after_a_success_discards_partial_audio(self):
        calls = 0
        def embed(left, right, **kwargs):
            nonlocal calls
            calls += 1
            left[:] = .5
            if calls == 2:
                raise RuntimeError("candidate pairs exhausted")
            return left, right, 0
        with patch.object(engine,"embed_bit_zero",side_effect=embed), patch.object(engine,"embed_bit_one",side_effect=embed), patch.object(engine,"calculate_lcbc",return_value=.99):
            # First bit is 0, so .99 passes its threshold.
            result = engine.embed_watermark(self.audio,44100,"A1B2C3D4",self.cfg)
        self.assertFalse(result.ok)
        self.assertIsNone(result.audio)
        self.assertEqual(result.error_code,"EMBEDDING_FAILED")
        self.assertIn("candidate pairs exhausted",result.message)
        self.assertEqual(result.metadata["successful_frames"],1)
        self.assertEqual(result.metadata["failed_frames"],1)
        self.assertEqual(result.metadata["unattempted_frames"],62)
        self.assertIsNone(result.metadata["peak_after"])
        self.assertEqual(result.metadata["per_frame_diagnostics"][-1]["frame_index"],1)
        np.testing.assert_array_equal(self.audio,self.original)

    def test_failed_threshold(self):
        with patch.object(engine,"calculate_lcbc",return_value=.9):
            result, _, _ = self.run_mocked(calculate_lcbc=lambda *args: .9)
        self.assertEqual(result.error_code,"EMBEDDING_FAILED")
        self.assertIn("threshold",result.message)
        self.assertIsNone(result.audio)

    def test_invalid_algorithm_output(self):
        for channel in [np.zeros(1), np.full(self.length,np.nan), np.zeros(self.length,dtype=np.float32)]:
            result, _, _ = self.run_mocked(embed_bit_zero=lambda *args, **kwargs: (channel,channel,0.1))
            self.assertEqual(result.error_code,"EMBEDDING_FAILED")
            self.assertIsNone(result.audio)

    def test_nonfinite_correlation(self):
        for correlations in [[np.nan], [.9,np.inf]]:
            with patch.object(engine,"calculate_lcbc",side_effect=correlations), patch.object(engine,"embed_bit_zero",return_value=(np.zeros(self.length),np.zeros(self.length),0.1)):
                result=engine.embed_watermark(self.audio,44100,"A1B2C3D4",self.cfg)
            self.assertEqual(result.error_code,"EMBEDDING_FAILED")

    def test_debug_prints_suppressed(self):
        def noisy(left,right,**kwargs):
            print("legacy debug")
            return left,right,.1
        capture=StringIO()
        with redirect_stdout(capture):
            result,_,_=self.run_mocked(embed_bit_zero=noisy)
        self.assertTrue(result.ok)
        self.assertEqual(capture.getvalue(),"")

    def test_20bps_capacity_and_no_amplitude_normalization(self):
        cfg=WatermarkConfig(embed_rate_bps=20)
        audio=np.full((255*2205+7,2),2.,dtype=np.float64)
        bits=build_repeated_watermark("A1B2C3D4",3,cfg)
        rho=[r for bit in bits for r in (.9,.995 if bit==0 else .79)]
        with patch.object(engine,"calculate_lcbc",side_effect=rho), patch.object(engine,"embed_bit_zero",side_effect=lambda l,r,**kw:(l,r,.1)), patch.object(engine,"embed_bit_one",side_effect=lambda l,r,**kw:(l,r,0)):
            result=engine.embed_watermark(audio,44100,"A1B2C3D4",cfg)
        self.assertTrue(result.ok)
        self.assertEqual(result.metadata["repeat_count"],3)
        self.assertEqual(result.metadata["embedded_bits"],192)
        self.assertEqual(result.metadata["unused_frames"],63)
        self.assertEqual(result.metadata["tail_samples"],7)
        self.assertEqual(result.metadata["coefficient_count"],299)
        self.assertEqual(result.metadata["peak_after"],2.)
        np.testing.assert_array_equal(audio,result.audio)


if __name__ == "__main__":
    unittest.main()
