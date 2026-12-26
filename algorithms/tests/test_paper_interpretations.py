from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import wavfile

from run_paper_interpretations import _best_norm_gain, _embed, _formula_audit, _operators
from src.compensated_extract import extract_compensated_wav
from src.dtcwt_transform import FRAME_SIZE, LOWPASS_SIZE, forward_frame_lowpasses
from src.frct import frct_matrix
from src.henon import HenonKey, mask_watermark
from src.watermark import SAMPLE_RATE, _PCM_SCALE, embed_wav


_KEY = HenonKey(a=1.4, b=0.3, c=0.2, d=0.4, x0=0.3, y0=0.5)


class PaperInterpretationsTests(unittest.TestCase):
    def test_vectorized_strict_reproduction_matches_existing_wav(self):
        rng = np.random.default_rng(53)
        pcm = rng.integers(-16000, 16000, size=64 * FRAME_SIZE, dtype=np.int16)
        frames = pcm.reshape(-1, FRAME_SIZE) / _PCM_SCALE
        bits = rng.integers(0, 2, size=len(frames), dtype=np.uint8)
        transform = frct_matrix(LOWPASS_SIZE, 0.2, a1=0.16)
        lowpass, synth = _operators("near_sym_a", "qshift_a", 13, None)
        np.testing.assert_allclose(frames @ lowpass, forward_frame_lowpasses(frames), atol=1e-12)
        embedded = _embed(
            frames, mask_watermark(bits, _KEY), lowpass @ transform.T, synth, transform,
            LOWPASS_SIZE, False, 0.2,
        )
        with TemporaryDirectory() as directory:
            source = Path(directory) / "input.wav"
            marked = Path(directory) / "marked.wav"
            wavfile.write(source, SAMPLE_RATE, pcm)
            embed_wav(source, marked, bits, _KEY)
            _, expected = wavfile.read(marked)
        np.testing.assert_array_equal(np.rint(embedded * _PCM_SCALE).astype(np.int16).ravel(), expected)

    def test_norm_watermark_and_blind_gain_use_same_energy_units(self):
        rng = np.random.default_rng(53)
        bits = rng.integers(0, 2, size=160, dtype=np.uint8)
        frames = rng.integers(-10000, 10000, size=(len(bits), FRAME_SIZE)) / _PCM_SCALE
        transform = frct_matrix(LOWPASS_SIZE, 0.2, a1=0.16)
        lowpass, synth = _operators("near_sym_a", "qshift_a", 13, None)
        embedded = _embed(
            frames, mask_watermark(bits, _KEY), lowpass @ transform.T, synth, transform,
            LOWPASS_SIZE, True, 0.2, calibrate=True,
        )
        with TemporaryDirectory() as directory:
            disturbed = Path(directory) / "attenuated.wav"
            pcm = np.rint(embedded.ravel() * (0.95 * _PCM_SCALE)).astype(np.int16)
            wavfile.write(disturbed, SAMPLE_RATE, pcm)
            decoded = extract_compensated_wav(disturbed, bits.size, _KEY, energy_norm=True)
        self.assertAlmostEqual(decoded.gain, 0.95, delta=0.003)
        np.testing.assert_array_equal(decoded.bits, bits)

    def test_printed_multiplier_cannot_guarantee_expected_bit(self):
        audit = _formula_audit()
        self.assertEqual(audit["both_equations_as_printed"]["decoded"], [0, 0])
        self.assertEqual(audit["scheme_with_consistent_multiplier"]["decoded"], [0, 1])
        self.assertEqual(audit["scheme_with_consistent_multiplier"]["decoded_after_gain_1.2"], [1, 1])
        self.assertEqual(audit["numeric_grid_mismatches"]["target_and_multiplier_corrected"], 0)


    def test_constant_gain_oracle_cannot_separate_equal_energies_with_different_bits(self):
        norms = np.array([0.21, 0.21, 0.34])
        expected = np.array([0, 1, 1])
        result = _best_norm_gain(norms, expected, 0.2)
        self.assertEqual(result["wrong_bits"], 1)
        self.assertEqual(result["compared_bits"], 3)
