import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from experiments.run import FIELDS
from stage4.matched import aggregate


class FormalPairingTest(unittest.TestCase):
    def test_formal_pair_requires_same_stage2_weight_and_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def write(name, methods, mode=""):
                path = root / name
                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDS)
                    writer.writeheader()
                    for method in methods:
                        writer.writerow(dict(
                            backend=method, position_mode=mode, checkpoint_role="formal" if mode else "",
                            sample="fixture", speaker_id="1", official_subset="test-clean", condition="clean",
                            length_request_s=1, bits=8, status="ok", complete_recovery=1,
                            embedded=1, duration_s=1, decoded_bits="01010101", expected_bits="01010101",
                        ))
                return path

            def receipt(path, mode, sha="a" * 64, stage=2):
                values = {
                    "status": "complete", "rows": 1,
                    "config": {"backend": "discretewm_lite", "checkpoint_role": "formal", "position_mode": mode},
                    "checkpoint_metadata": {"format_version": 1, "stage": stage,
                                            "step": 12, "manipulator_trained": stage == 2},
                    "checkpoint_sha256": sha, "model_revision": "c" * 40,
                    "input_manifest_sha256": {"manifest.csv": "d" * 64}, "device_request": "cpu",
                }
                path.with_suffix(".run.json").write_text(json.dumps(values))

            reference = write("reference.csv", ["baseline", "wavmark"])
            fixed = write("fixed.csv", ["discretewm_lite"], "fixed")
            local = write("localized.csv", ["discretewm_lite"], "localized")
            receipt(fixed, "fixed")
            actual = hashlib.sha256(reference.read_bytes()).hexdigest()
            args = {"reference": reference, "reference_sha256": actual, "lite_fixed": fixed,
                    "lite_localized": local, "verify_formal_receipts": True}

            receipt(local, "localized", stage=1)
            with self.assertRaisesRegex(ValueError, "Stage 2"):
                aggregate(None, None, root, **args)
            receipt(local, "localized", sha="b" * 64)
            with self.assertRaisesRegex(ValueError, "different formal run provenance"):
                aggregate(None, None, root, **args)
            receipt(local, "localized")
            with self.assertRaisesRegex(ValueError, "Historical trial"):
                aggregate(None, None, root, **dict(args, reference_sha256="e" * 64))
            aggregate(None, None, root, **args)
            verified = json.loads((root / "matched_pairing.json").read_text())
            self.assertEqual(verified["verified_formal_run"]["checkpoint_sha256"], "a" * 64)
            self.assertEqual(verified["verified_reference_sha256"], actual)


if __name__ == "__main__":
    unittest.main()
