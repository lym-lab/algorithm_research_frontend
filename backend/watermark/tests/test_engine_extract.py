"""Fixed-boundary extraction unit tests; mocked LCBC is not WAV validation."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WatermarkConfig
from payload import (build_repeated_watermark, decode_repeated_watermark,
                     decrypt_payload_block, encrypt_payload_block)
import engine


class EngineExtractTests(unittest.TestCase):
    def setUp(self):
        self.cfg = WatermarkConfig()
        self.length = self.cfg.frame_length(44100)
        self.block = build_repeated_watermark("A1B2C3D4", 1, self.cfg)

    def extract_bits(self, bits, unused_frames=0, tail_samples=0, config=None):
        cfg = self.cfg if config is None else config
        length = cfg.frame_length(44100)
        audio = np.full((len(bits) * length + unused_frames * length + tail_samples, 2), .1)
        original = audio.copy()
        rho = [cfg.decision_threshold + .01 if bit == 0 else cfg.decision_threshold - .01 for bit in bits]
        with patch.object(engine, "calculate_lcbc", side_effect=rho) as lcbc:
            result = engine.extract_watermark(audio, 44100, cfg)
        np.testing.assert_array_equal(audio, original)
        return result, lcbc

    def damaged_block(self):
        plain = decrypt_payload_block(self.block, self.cfg)
        plain[0] ^= 1
        return encrypt_payload_block(plain, self.cfg)

    def test_single_block_and_metadata(self):
        result, lcbc = self.extract_bits(self.block)
        self.assertTrue(result.ok, result.message)
        self.assertEqual(result.payload_hex, "A1B2C3D4")
        self.assertIsNone(result.error_code)
        self.assertEqual(len(result.blocks), 1)
        expected = dict(sample_rate=44100, embed_rate_bps=10, gamma=.136,
                        frame_length=4410, coefficient_count=599, total_frames=64,
                        block_length=64, total_blocks=1, extracted_bits=64,
                        valid_blocks=1, invalid_blocks=0, sync_success_rate=1.,
                        unused_frames=0, tail_samples=0)
        for key, value in expected.items():
            self.assertEqual(result.metadata[key], value, key)
        self.assertAlmostEqual(result.metadata["decision_threshold"], .895)
        self.assertEqual(lcbc.call_count, 64)
        for call in lcbc.call_args_list:
            self.assertEqual(call.args[0].shape, (4410,))
            self.assertEqual(call.args[1].shape, (4410,))
            self.assertEqual(call.args[2], .136)

    def test_decoder_reused_and_strict_threshold(self):
        # Ones are exactly at threshold; zeros are only one representable step above.
        threshold = self.cfg.decision_threshold
        rho = [np.nextafter(threshold, np.inf) if bit == 0 else threshold for bit in self.block]
        audio = np.zeros((64 * self.length, 2), dtype=np.float64)
        with patch.object(engine, "calculate_lcbc", side_effect=rho), patch.object(
            engine, "decode_repeated_watermark", wraps=decode_repeated_watermark
        ) as decoder:
            result = engine.extract_watermark(audio, 44100, self.cfg)
        self.assertTrue(result.ok)
        decoder.assert_called_once()
        np.testing.assert_array_equal(decoder.call_args.args[0], self.block)
        self.assertEqual(decoder.call_args.args[0].dtype, np.uint8)
        self.assertIs(decoder.call_args.args[1], self.cfg)

    def test_multiple_agreeing_blocks(self):
        for count in (2, 3):
            with self.subTest(count=count):
                result, _ = self.extract_bits(np.tile(self.block, count))
                self.assertTrue(result.ok)
                self.assertEqual(result.payload_hex, "A1B2C3D4")
                self.assertEqual(result.metadata["valid_blocks"], count)
                self.assertEqual(result.metadata["total_blocks"], count)
                self.assertEqual(result.metadata["sync_success_rate"], 1.)

    def test_partial_sync_failure(self):
        result, _ = self.extract_bits(np.concatenate((self.block, self.damaged_block(), self.block)))
        self.assertTrue(result.ok)
        self.assertEqual(result.payload_hex, "A1B2C3D4")
        self.assertEqual(result.metadata["valid_blocks"], 2)
        self.assertEqual(result.metadata["invalid_blocks"], 1)
        self.assertAlmostEqual(result.metadata["sync_success_rate"], 2/3)
        self.assertEqual(result.blocks[1].reason, "sync_mismatch")
        self.assertIsNone(result.blocks[1].payload_hex)
        self.assertEqual(result.metadata["per_block_diagnostics"][1],
                         dict(block_index=1, sync_ok=False, reason="sync_mismatch"))

    def test_conflict_without_majority_vote(self):
        other = build_repeated_watermark("00000001", 1, self.cfg)
        result, _ = self.extract_bits(np.concatenate((self.block, self.block, other)))
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "PAYLOAD_CONFLICT")
        self.assertIsNone(result.payload_hex)
        self.assertEqual([block.payload_hex for block in result.blocks],
                         ["A1B2C3D4", "A1B2C3D4", "00000001"])
        self.assertEqual(result.metadata["valid_blocks"], 3)

    def test_all_sync_fail(self):
        result, _ = self.extract_bits(np.tile(self.damaged_block(), 2))
        self.assertFalse(result.ok)
        self.assertEqual(result.error_code, "NO_VALID_SYNC")
        self.assertIsNone(result.payload_hex)
        self.assertEqual(result.metadata["invalid_blocks"], 2)
        self.assertEqual(result.metadata["sync_success_rate"], 0.)
        self.assertEqual(len(result.blocks), 2)

    def test_unused_frames_and_tail_are_not_extracted(self):
        result, lcbc = self.extract_bits(self.block, unused_frames=63, tail_samples=3642)
        self.assertTrue(result.ok)
        self.assertEqual(lcbc.call_count, 64)
        self.assertEqual(result.metadata["total_frames"], 127)
        self.assertEqual(result.metadata["unused_frames"], 63)
        self.assertEqual(result.metadata["tail_samples"], 3642)
        self.assertEqual(result.metadata["extracted_bits"], 64)

    def test_20bps(self):
        result, _ = self.extract_bits(np.tile(self.block, 3), unused_frames=63,
                                      tail_samples=1437, config=replace(self.cfg, embed_rate_bps=20))
        self.assertTrue(result.ok)
        self.assertEqual(result.metadata["frame_length"], 2205)
        self.assertEqual(result.metadata["coefficient_count"], 299)
        self.assertEqual(result.metadata["total_frames"], 255)
        self.assertEqual(result.metadata["total_blocks"], 3)

    def test_invalid_audio(self):
        for audio in (None, [[0., 0.]], np.zeros(10), np.zeros((10,1)), np.zeros((10,3)),
                      np.zeros((2,3,2)), np.zeros((0,2)), np.zeros((64,2),dtype=np.float32),
                      np.zeros((64,2),dtype=int), np.zeros((64,2),dtype=complex)):
            with self.subTest(shape=getattr(audio,"shape",None)):
                result = engine.extract_watermark(audio,44100,self.cfg)
                self.assertFalse(result.ok)
                self.assertIsNone(result.payload_hex)
                self.assertEqual(result.error_code,"INVALID_ARGUMENT")

    def test_nonfinite_audio(self):
        for value in (np.nan,np.inf,-np.inf):
            audio = np.full((10,2),value,dtype=np.float64)
            self.assertEqual(engine.extract_watermark(audio,44100,self.cfg).error_code,"INVALID_ARGUMENT")

    def test_invalid_rate_and_config(self):
        audio = np.zeros((64*self.length,2))
        for rate in (48000,44101,True,44100.,None,np.inf):
            with self.subTest(rate=rate):
                self.assertEqual(engine.extract_watermark(audio,rate,self.cfg).error_code,"INVALID_ARGUMENT")
        for cfg in (None,WatermarkConfig(payload_bits=8)):
            self.assertEqual(engine.extract_watermark(audio,44100,cfg).error_code,"INVALID_ARGUMENT")

    def test_insufficient_capacity(self):
        with patch.object(engine,"calculate_lcbc") as lcbc:
            result=engine.extract_watermark(np.zeros((63*self.length+7,2)),44100,self.cfg)
            lcbc.assert_not_called()
        self.assertEqual(result.error_code,"INSUFFICIENT_CAPACITY")
        self.assertIsNone(result.payload_hex)
        self.assertEqual(result.blocks,())
        self.assertEqual(result.metadata["total_blocks"],0)
        self.assertEqual(result.metadata["tail_samples"],7)

    def test_invalid_lcbc_is_not_a_one_bit(self):
        audio=np.zeros((64*self.length,2))
        for value in (np.nan,np.inf,-np.inf):
            with patch.object(engine,"calculate_lcbc",side_effect=[.9,value]), patch.object(engine,"decode_repeated_watermark") as decoder:
                result=engine.extract_watermark(audio,44100,self.cfg)
                decoder.assert_not_called()
            self.assertEqual(result.error_code,"EXTRACTION_FAILED")
            self.assertEqual(result.metadata["failed_frame_index"],1)
            self.assertEqual(result.metadata["extracted_bits"],1)
            self.assertIsNone(result.payload_hex)
            self.assertIsNone(result.metadata["valid_blocks"])

    def test_lcbc_exception_reports_original_reason(self):
        with patch.object(engine,"calculate_lcbc",side_effect=ValueError("zero variance")):
            result=engine.extract_watermark(np.zeros((64*self.length,2)),44100,self.cfg)
        self.assertEqual(result.error_code,"EXTRACTION_FAILED")
        self.assertEqual(result.metadata["failed_frame_index"],0)
        self.assertIn("ValueError: zero variance",result.message)
        self.assertEqual(result.blocks,())

    def test_decoder_exception(self):
        with patch.object(engine,"decode_repeated_watermark",side_effect=ValueError("PN length invalid")):
            result,_=self.extract_bits(self.block)
        self.assertEqual(result.error_code,"DECODE_FAILED")
        self.assertIn("PN length invalid",result.message)
        self.assertIsNone(result.payload_hex)


if __name__ == "__main__":
    unittest.main()
