from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import wavfile

from src.compensated_extract import _refine_gain, _scores, extract_compensated_wav
from src.dtcwt_transform import FRAME_SIZE
from src.henon import HenonKey
from src.watermark import SAMPLE_RATE, embed_wav


_KEY = HenonKey(a=1.4, b=0.3, c=0.2, d=0.4, x0=0.3, y0=0.5)


class CompensatedExtractionTests(unittest.TestCase):
    def test_quarter_bin_scores_do_not_depend_on_bit_value(self):
        np.testing.assert_allclose(_scores(np.array([0.05, 0.15, 0.25]), np.array([1.0]), 0.2), [1.0])

    def test_gain_and_negative_shift_are_estimated_from_marked_wav(self):
        rng = np.random.default_rng(53)
        bits = rng.integers(0, 2, size=128, dtype=np.uint8)
        sample_count = bits.size * FRAME_SIZE + 40
        time = np.arange(sample_count) / SAMPLE_RATE
        audio = 0.35 * np.sin(2 * np.pi * 440 * time) + 0.15 * np.sin(2 * np.pi * 880 * time)
        audio += rng.uniform(-0.05, 0.05, size=sample_count)
        with TemporaryDirectory() as folder:
            source = Path(folder) / "original.wav"
            marked = Path(folder) / "marked.wav"
            attacked = Path(folder) / "attacked.wav"
            wavfile.write(source, SAMPLE_RATE, np.rint(audio * 32768).astype(np.int16))
            embed_wav(source, marked, bits, _KEY, calibrate=True, calibration_margin=0.20)
            _, pcm = wavfile.read(marked)
            source.unlink()
            marked.unlink()
            pcm = np.rint(0.91 * np.pad(pcm[5:], (0, 5))).astype(np.int16)
            wavfile.write(attacked, SAMPLE_RATE, pcm)
            result = extract_compensated_wav(attacked, bits.size, _KEY)
        self.assertEqual(result.lag_samples, -5)
        self.assertEqual(result.first_bit, 1)
        self.assertAlmostEqual(result.gain, 0.91, places=3)
        np.testing.assert_array_equal(result.bits, bits[1:])

    def test_known_codec_delay_returns_only_intact_bits_after_tail_loss(self):
        rng = np.random.default_rng(53)
        bits = rng.integers(0, 2, size=160, dtype=np.uint8)
        pcm = rng.integers(-11000, 11000, size=bits.size * FRAME_SIZE, dtype=np.int16)
        with TemporaryDirectory() as folder:
            source = Path(folder) / "original.wav"
            marked = Path(folder) / "marked.wav"
            attacked = Path(folder) / "attacked.wav"
            wavfile.write(source, SAMPLE_RATE, pcm)
            embed_wav(source, marked, bits, _KEY, calibrate=True, calibration_margin=0.20)
            _, marked_pcm = wavfile.read(marked)
            delayed = np.pad(marked_pcm, (528, 0))[:pcm.size - 500]
            wavfile.write(attacked, SAMPLE_RATE, np.rint(1.12 * delayed).astype(np.int16))
            with self.assertRaisesRegex(ValueError, "capacity"):
                extract_compensated_wav(attacked, bits.size, _KEY, lag_hint=528)

            result = extract_compensated_wav(
                attacked, bits.size, _KEY, lag_hint=528, max_tail_loss=3,
            )
        self.assertEqual(result.lag_samples, 528)
        self.assertEqual(result.first_bit, 0)
        self.assertAlmostEqual(result.gain, 1.12, delta=0.002)
        np.testing.assert_array_equal(result.bits, bits[:-3])

    def test_gain_refinement_finds_the_nearby_quantization_centers(self):
        expected_gain = 0.9507
        centers = 0.05 + 0.1 * np.arange(1, 200)
        self.assertAlmostEqual(_refine_gain(centers * expected_gain**2, 0.95, 0.2), expected_gain, places=4)
