"""Protocol checks without audio processing."""
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WatermarkConfig
import payload as protocol
from watermark_codec import generate_pn, encrypt_watermark, decrypt_watermark


class PayloadTests(unittest.TestCase):
    def setUp(self):
        self.cfg = WatermarkConfig()
        self.bits = protocol.payload_hex_to_bits("A1B2C3D4", self.cfg)
        self.plain = protocol.build_plaintext_block(self.bits, self.cfg)
        self.block = protocol.encrypt_payload_block(self.plain, self.cfg)

    def test_hex_roundtrip_and_bit_order(self):
        for value in ["00000000", "00000001", "12345678", "A1B2C3D4", "FFFFFFFF", "a1b2c3d4"]:
            with self.subTest(value=value):
                bits = protocol.payload_hex_to_bits(value, self.cfg)
                self.assertEqual(bits.dtype, np.uint8)
                self.assertEqual(bits.size, 32)
                self.assertEqual(protocol.bits_to_payload_hex(bits, self.cfg), value.upper())
        self.assertEqual("".join(map(str, self.bits)), "10100001101100101100001111010100")
        leading = protocol.payload_hex_to_bits("00000001", self.cfg)
        np.testing.assert_array_equal(leading, [0] * 31 + [1])

    def test_plaintext_layout_and_inputs_untouched(self):
        sync = np.array([int(bit) for bit in self.cfg.sync_code], dtype=np.uint8)
        self.assertEqual(self.plain.size, 64)
        self.assertEqual(self.plain.dtype, np.uint8)
        np.testing.assert_array_equal(self.plain[:16], sync)
        np.testing.assert_array_equal(self.plain[16:32], sync)
        np.testing.assert_array_equal(self.plain[32:], self.bits)
        before = self.plain.copy()
        bits_before = self.bits.copy()
        protocol.build_plaintext_block(self.bits, self.cfg)
        protocol.encrypt_payload_block(self.plain, self.cfg)
        protocol.decrypt_payload_block(self.plain, self.cfg)
        np.testing.assert_array_equal(self.plain, before)
        np.testing.assert_array_equal(self.bits, bits_before)

    def test_xor_and_legacy_interface(self):
        self.assertEqual(self.block.size, 64)
        self.assertEqual(self.block.dtype, np.uint8)
        np.testing.assert_array_equal(protocol.decrypt_payload_block(self.block, self.cfg), self.plain)
        np.testing.assert_array_equal(self.block, self.plain ^ generate_pn(64, 42))
        other = protocol.encrypt_payload_block(self.plain, replace(self.cfg, pn_seed=2026))
        self.assertFalse(np.array_equal(other, self.block))
        old = encrypt_watermark("10110010", "01011010", 2026)
        self.assertEqual(decrypt_watermark(old, 8, 2026), (True, "01011010"))
        np.testing.assert_array_equal(
            self.block, encrypt_watermark(self.cfg.sync_code, "".join(map(str, self.bits)), 42)
        )

    def test_repeats_generate_pn_once(self):
        for count in (1, 2, 3):
            with self.subTest(count=count):
                with patch.object(protocol, "generate_pn", wraps=generate_pn) as generator:
                    repeated = protocol.build_repeated_watermark("A1B2C3D4", count, self.cfg)
                    generator.assert_called_once_with(64, 42)
                self.assertEqual(repeated.dtype, np.uint8)
                self.assertEqual(repeated.size, count * 64)
                for block in repeated.reshape(count, 64):
                    np.testing.assert_array_equal(block, self.block)
                    self.assertEqual(protocol.decode_payload_block(block, self.cfg).payload_hex, "A1B2C3D4")

    def damaged_block(self, index):
        damaged = self.plain.copy()
        damaged[index] ^= 1
        return protocol.encrypt_payload_block(damaged, self.cfg)

    def test_sync_checks_and_failure_hides_payload(self):
        result = protocol.decode_payload_block(self.block, self.cfg)
        self.assertTrue(result.sync_ok)
        self.assertEqual(result.payload_bits, tuple(map(int, self.bits)))
        self.assertEqual(result.payload_hex, "A1B2C3D4")
        self.assertIsNone(result.reason)
        for index in (0, 16):
            failed = protocol.decode_payload_block(self.damaged_block(index), self.cfg)
            self.assertFalse(failed.sync_ok)
            self.assertIsNone(failed.payload_bits)
            self.assertIsNone(failed.payload_hex)
            self.assertEqual(failed.reason, "sync_mismatch")
        with self.assertRaises(FrozenInstanceError):
            result.sync_ok = False
        with self.assertRaises(TypeError):
            result.payload_bits[0] = 0

    def test_sync_compares_copies(self):
        plain = self.plain.copy()
        plain[0] ^= 1
        plain[16] ^= 1
        encrypted = protocol.encrypt_payload_block(plain, self.cfg)
        self.assertTrue(protocol.decode_payload_block(encrypted, self.cfg).sync_ok)

    def test_multiple_identical_blocks(self):
        for count in (2, 3):
            result = protocol.decode_repeated_watermark(np.tile(self.block, count), self.cfg)
            self.assertEqual((result.total_blocks, result.valid_blocks, result.invalid_blocks), (count, count, 0))
            self.assertEqual(result.sync_success_rate, 1.0)
            self.assertEqual(result.trailing_bits, 0)
            self.assertEqual(len(result.blocks), count)

    def test_mixed_blocks_and_distinct_ids(self):
        other = protocol.build_repeated_watermark("00000001", 1, self.cfg)
        received = np.concatenate((self.block, self.damaged_block(16), other, [1, 0, 1]))
        before = received.copy()
        result = protocol.decode_repeated_watermark(received, self.cfg)
        self.assertEqual((result.total_blocks, result.valid_blocks, result.invalid_blocks), (3, 2, 1))
        self.assertEqual(result.trailing_bits, 3)
        self.assertAlmostEqual(result.sync_success_rate, 2 / 3)
        self.assertEqual(tuple(block.payload_hex for block in result.blocks), ("A1B2C3D4", None, "00000001"))
        np.testing.assert_array_equal(received, before)
        self.assertIsInstance(result.blocks, tuple)

    def test_short_empty_and_all_invalid(self):
        for values in ([], np.array([], dtype=np.uint8), [1] * 63):
            result = protocol.decode_repeated_watermark(values, self.cfg)
            self.assertEqual(result.total_blocks, 0)
            self.assertEqual(result.valid_blocks, 0)
            self.assertEqual(result.invalid_blocks, 0)
            self.assertEqual(result.trailing_bits, len(values))
            self.assertEqual(result.blocks, ())
            self.assertIsNone(result.sync_success_rate)
        result = protocol.decode_repeated_watermark(self.damaged_block(0), self.cfg)
        self.assertEqual(result.sync_success_rate, 0.0)
        self.assertEqual(result.invalid_blocks, 1)

    def test_invalid_hex(self):
        for value in (None, 12345678, "", "1234567", "123456789", "0x12345678", "G1234567", "1234567 ", "１２３４５６７８"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    protocol.payload_hex_to_bits(value, self.cfg)

    def test_invalid_bits_and_lengths(self):
        for length, functions in [(32, (protocol.bits_to_payload_hex, protocol.build_plaintext_block)),
                                   (64, (protocol.encrypt_payload_block, protocol.decrypt_payload_block, protocol.decode_payload_block))]:
            invalid = [[0] * (length - 1), [0] * (length + 1), [[0] * length], [0] * (length - 1) + [2],
                       [0] * (length - 1) + [256], [0] * (length - 1) + [0.5],
                       [0] * (length - 1) + [float("nan")], [0] * (length - 1) + [float("inf")],
                       ["0"] * length, None, np.zeros(length, dtype=complex)]
            for function in functions:
                for values in invalid:
                    with self.subTest(function=function.__name__, values=repr(values)):
                        with self.assertRaises(ValueError):
                            function(values, self.cfg)
        with self.assertRaises(ValueError):
            protocol.decode_repeated_watermark([0] * 64 + [256], self.cfg)

    def test_invalid_config_all_entry_points(self):
        calls = [(protocol.payload_hex_to_bits, ("12345678",)), (protocol.bits_to_payload_hex, (self.bits,)),
                 (protocol.build_plaintext_block, (self.bits,)), (protocol.encrypt_payload_block, (self.plain,)),
                 (protocol.decrypt_payload_block, (self.block,)), (protocol.build_repeated_watermark, ("12345678", 1)),
                 (protocol.decode_payload_block, (self.block,)), (protocol.decode_repeated_watermark, ([],))]
        for cfg in (None, WatermarkConfig(payload_bits=8)):
            for function, args in calls:
                with self.subTest(function=function.__name__):
                    with self.assertRaises(ValueError):
                        function(*args, cfg)

    def test_invalid_repeats(self):
        for count in (True, np.bool_(True), 0, -1, 1.0, "2", None, float("inf")):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    protocol.build_repeated_watermark("12345678", count, self.cfg)

    def test_wrong_pn_length_and_values(self):
        for pn in (np.zeros(63, dtype=np.uint8), np.zeros(1, dtype=np.uint8), np.full(64, 256)):
            with patch.object(protocol, "generate_pn", return_value=pn):
                with self.assertRaises(ValueError):
                    protocol.encrypt_payload_block(self.plain, self.cfg)
                with self.assertRaises(ValueError):
                    protocol.decrypt_payload_block(self.block, self.cfg)


if __name__ == "__main__":
    unittest.main()
