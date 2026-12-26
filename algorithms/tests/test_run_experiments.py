from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import wavfile

from run_experiments import _attack_metrics, _decode_pcm, _estimate_lag, _KEY
from src.dtcwt_transform import FRAME_SIZE
from src.watermark import SAMPLE_RATE, embed_wav


class AlignmentExperimentTests(unittest.TestCase):
    def test_correlation_recovers_signed_lag_in_decoded_audio(self):
        reference = np.random.default_rng(53).integers(-8000, 8000, 9000, dtype=np.int16)
        for lag in (-137, 0, 641):
            with self.subTest(lag=lag):
                decoded = np.pad(reference, (lag, 0)) if lag > 0 else reference[-lag:]
                estimated, score = _estimate_lag(reference, decoded, SAMPLE_RATE)
                self.assertEqual(estimated, lag)
                self.assertGreater(score, 0.99)

    def test_known_shift_scores_only_the_same_complete_frames(self):
        bits = np.array([1, 0, 1, 0, 0, 1], dtype=np.uint8)
        pcm = np.random.default_rng(0).integers(-8000, 8000, bits.size * FRAME_SIZE, dtype=np.int16)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "input.wav"
            marked = folder / "marked.wav"
            attacked = folder / "shift.wav"
            wavfile.write(source, SAMPLE_RATE, pcm)
            embed_wav(source, marked, bits, _KEY, calibrate=True, calibration_margin=0.2)
            _, encoded = wavfile.read(marked)
            wavfile.write(attacked, SAMPLE_RATE, np.pad(encoded[:-5], (5, 0)))
            metrics = _attack_metrics(attacked, "right_shift_5_samples", SAMPLE_RATE, encoded, bits, 0.2)

            self.assertEqual(metrics["compared_bits"], 6)
            aligned = metrics["alignment"]
            self.assertEqual(aligned["first_bit"], 0)
            self.assertEqual(aligned["compared_bits"], 5)
            self.assertEqual(aligned["aligned"]["wrong_bits"], 0)
            self.assertEqual(aligned["lag_samples"], 5)

            # When the leading partial frame is lost, the mask still uses all six bits.
            restored, intact = _decode_pcm(attacked, encoded[5:], SAMPLE_RATE, bits.size, 0.2, lag=-5)
            self.assertEqual(intact, slice(1, 6))
            np.testing.assert_array_equal(restored[intact], bits[intact])
