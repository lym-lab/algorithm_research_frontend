import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from a095_experiments.metrics import audio_stats, normalize_text, word_error_rate


class WerTest(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_text("Hello, WORLD! It's 2026."), "hello world it s 2026")

    def test_perfect(self):
        result = word_error_rate("hello world", "hello world")
        self.assertEqual(result["wer"], 0.0)
        self.assertEqual(result["ref_words"], 2)

    def test_substitution(self):
        result = word_error_rate("a b c d", "a x c d")
        self.assertAlmostEqual(result["wer"], 0.25)
        self.assertEqual(result["substitutions"], 1)

    def test_deletion(self):
        result = word_error_rate("a b c d", "a c d")
        self.assertAlmostEqual(result["wer"], 0.25)
        self.assertEqual(result["deletions"], 1)

    def test_insertion(self):
        result = word_error_rate("a b c d", "a b x c d")
        self.assertAlmostEqual(result["wer"], 0.25)
        self.assertEqual(result["insertions"], 1)

    def test_punctuation_and_case(self):
        result = word_error_rate("THE CAT SAT", "The cat, sat!")
        self.assertEqual(result["wer"], 0.0)

    def test_empty_reference(self):
        self.assertIsNone(word_error_rate("", "anything")["wer"])


class AudioStatsTest(unittest.TestCase):
    def test_clipping_and_duration(self):
        sr = 16000
        wave = np.zeros(sr, dtype=np.float32)
        wave[:100] = 1.0
        wave[100:200] = -1.0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.wav"
            sf.write(path, wave, sr, subtype="PCM_16")
            stats = audio_stats(path)
        self.assertEqual(stats["sample_rate"], sr)
        self.assertAlmostEqual(stats["duration_sec"], 1.0, places=3)
        self.assertGreater(stats["clipped_ratio"], 0.005)
        self.assertGreaterEqual(stats["peak_dbfs"], -0.01)


class MethodConfigTest(unittest.TestCase):
    def test_methods(self):
        from a095_experiments.methods import load_methods
        _, methods = load_methods()
        by_id = {m.id: m for m in methods}
        self.assertEqual(set(by_id), {"original", "seedvc", "global", "token", "smooth21"})
        self.assertEqual((by_id["global"].scale1, by_id["global"].scale2), (1.2, 2.9))
        self.assertEqual((by_id["token"].scale1, by_id["token"].scale2), (0.1, 1.3))
        self.assertEqual((by_id["smooth21"].scale1, by_id["smooth21"].scale2), (1.1, 2.8))
        self.assertEqual(by_id["smooth21"].projection_mode, "smooth")
        self.assertEqual(by_id["smooth21"].smooth_kernel, 21)
        # Baseline uses standard CFG: projection disabled by scale1=0, CFG rate 0.7.
        self.assertEqual(by_id["seedvc"].scale1, 0.0)
        self.assertEqual(by_id["seedvc"].scale2, 0.7)
        self.assertFalse(by_id["seedvc"].convert_style)
        self.assertEqual(by_id["seedvc"].target, "ar_ref")


if __name__ == "__main__":
    unittest.main()
