import json
from pathlib import Path
import tempfile
import unittest
import wave

from uniap.prepare import validate_manifests


class ManifestTests(unittest.TestCase):
    def test_audio_contract_and_split_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with wave.open(str(root / "a.wav"), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(b"\x00\x00" * 160)
            row = {"id": "a", "audio": "a.wav", "text": "hello"}
            train = root / "train.jsonl"
            train.write_text(json.dumps(row) + "\n")
            self.assertAlmostEqual(validate_manifests({"train": train})["splits"]["train"]["seconds"], 0.01)
            test = root / "test.jsonl"
            test.write_text(json.dumps(dict(row, id="b")) + "\n")
            with self.assertRaisesRegex(ValueError, "reused audio"):
                validate_manifests({"train": train, "test": test})
            with self.assertRaisesRegex(ValueError, "expected mono"):
                validate_manifests({"train": train}, sample_rate=8000)


if __name__ == "__main__":
    unittest.main()
