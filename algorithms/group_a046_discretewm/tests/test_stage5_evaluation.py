import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.backends import Lite, TrialUnavailable
from experiments.run import FIELDS, evaluate_trial
from experiments.summarize import describe
from quality import WidebandPESQ
from stage4.matched import aggregate
from watermark.baseline import _write_wav


class ReadbackTest(unittest.TestCase):
    def setUp(self):
        mock_load = patch("experiments.backends._load_model")
        self.mock_load = mock_load.start()
        self.addCleanup(mock_load.stop)

    def test_model_mismatch_survives_clean_and_attacked_trials(self):
        from types import SimpleNamespace

        samples = np.sin(np.arange(2400) / 10) * 0.1

        def embed(source, target, message, *, position_mode, **kwargs):
            self.assertEqual(len(message), 8)
            _write_wav(target, samples)
            return {"output_path": target, "duration_sec": .1, "sample_rate": 24000,
                    "bit_length": 8, "position_mode": position_mode}

        def extract(source, length, *, position_mode, **kwargs):
            return {"watermark": "11111111", "bit_length": length,
                    "position_mode": position_mode, "confidence": .75}

        self.mock_load.return_value = (SimpleNamespace(embed=embed, extract=extract), "fixture")
        backend = Lite("fixture", "localized")
        shared = dict(selection_seed=7, crop_seed=2, duration_s=.1, trial=0, bits=8,
                      sample="fixture", speaker_id="1", official_subset="test-clean")
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            source = work / "source.wav"
            _write_wav(source, samples)
            clean, gain, control = evaluate_trial(
                shared, ["clean", "scale90", "unmarked"], backend, source, samples,
                "10100101", work, WidebandPESQ(False), None,
            )
        self.assertEqual(clean["embedded"], 1)
        self.assertEqual(clean["status"], "payload_failed")
        self.assertEqual(clean["raw_bits"], "11111111")
        self.assertEqual(clean["candidate_ber"], .5)
        self.assertEqual(gain["candidate_ber"], .5)
        self.assertEqual(control["status"], "detector_unavailable")
        self.assertNotIn("false_accept", control)
        summary = describe([{key: "" if value is None else str(value)
                             for key, value in clean.items()}], bootstrap=False)
        self.assertEqual(summary["clean_roundtrip_failures"], 1)
        self.assertEqual(summary["candidate_ber_coverage"], 1)
        self.assertEqual(summary["wav_embed_success_rate_all"], 1)

    def test_explicit_capacity_rejection_has_distinct_status(self):
        from types import SimpleNamespace

        def fail(*args, **kwargs):
            raise ValueError("Insufficient capacity: 32 bits require 32 frames, but audio has only 25")

        self.mock_load.return_value = (SimpleNamespace(embed=fail, extract=fail), "fixture")
        backend = Lite("fixture", "fixed")
        for call, args in ((backend.embed, ("in.wav", "out.wav", "1" * 32, 42, 1920)),
                           (backend.extract, ("out.wav", 32, 42))):
            with self.assertRaises(TrialUnavailable) as caught:
                call(*args)
            self.assertEqual(caught.exception.status, "capacity_short")


class MatchedTest(unittest.TestCase):
    def test_modes_pair_without_combining_lengths_or_smoke_with_formal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def write(name, backend, mode="", role=""):
                path = root / name
                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDS)
                    writer.writeheader()
                    for width in (8, 32):
                        writer.writerow(dict(backend=backend, position_mode=mode, checkpoint_role=role,
                                             sample="clip", speaker_id="1", official_subset="test-clean",
                                             length_request_s=1, bits=width, condition="clean", status="payload_failed",
                                             duration_s=1, embedded=1, complete_recovery=0, candidate_ber=.5,
                                             decoded_bits="0" * width, expected_bits="10" * (width // 2),
                                             loss_missing_as_error=.5))
                return path

            baseline = write("baseline.csv", "baseline")
            wavmark = write("wavmark.csv", "wavmark")
            fixed = write("fixed.csv", "discretewm_lite", "fixed", "formal")
            localized = write("localized.csv", "discretewm_lite", "localized", "formal")
            aggregate(baseline, [wavmark], root, lite_fixed=fixed, lite_localized=localized)
            with (root / "matched_summary.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            compared = [r for r in rows if r["subset"] == "all" and r["condition"] == "clean"]
            self.assertEqual(len(compared), 8)
            self.assertEqual({r["attempts"] for r in compared}, {"1"})
            smoke = write("smoke.csv", "discretewm_lite", "localized", "smoke")
            with self.assertRaises(ValueError):
                aggregate(baseline, [wavmark], root, lite_fixed=fixed, lite_localized=smoke, allow_smoke=True)


if __name__ == "__main__":
    unittest.main()
