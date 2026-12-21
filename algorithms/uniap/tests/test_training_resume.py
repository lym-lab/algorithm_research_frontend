import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave
import torch
import numpy as np
from uniap.train import main as train_main
from uniap.evaluate import main as evaluate_main
from test_pipeline import SyntheticAcousticModel


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        torch.jit.script(SyntheticAcousticModel()).save(str(self.root / "model.pt"))
        (self.root / "alphabet.json").write_text(json.dumps(["a", "b", ""]))
        rows = []
        for index in range(3):
            name = str(index) + ".wav"
            with wave.open(str(self.root / name), "wb") as handle:
                handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                handle.writeframes(np.random.RandomState(index).randint(-300, 300, 1600 + index * 320).astype("<i2").tobytes())
            rows.append({"id": str(index), "audio": name, "text": "ab"})
        (self.root / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:2]))
        (self.root / "test.jsonl").write_text(json.dumps(rows[2]) + "\n")
        self.common = ["--model", str(self.root / "model.pt"), "--alphabet", str(self.root / "alphabet.json"), "--input-scale", "pcm16"]

    def tearDown(self):
        self.temp.cleanup()

    def train(self, name, epochs=1, micro=1, extra=None):
        output = self.root / name
        args = ["train"] + self.common + ["--train", str(self.root / "train.jsonl"), "--output", str(output),
                "--batch-size", "2", "--microbatch-size", str(micro), "--max-epochs", str(epochs)] + (extra or [])
        with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
            train_main()
        return torch.load(output / "last.pt", weights_only=True)

    def test_resume_matches_uninterrupted_training(self):
        reference = self.train("whole", epochs=2)
        self.train("resume", epochs=1)
        resumed = self.train("resume", epochs=2, extra=["--resume", str(self.root / "resume/last.pt")])
        torch.testing.assert_close(reference["chunk_pcm16"], resumed["chunk_pcm16"], rtol=0, atol=0)
        self.assertEqual(resumed["epoch"], 2)

    def test_microbatch_matches_full_batch_and_random_pool_evaluation(self):
        small = self.train("micro", micro=1)
        full = self.train("full", micro=2)
        torch.testing.assert_close(small["chunk_pcm16"], full["chunk_pcm16"], atol=1e-4, rtol=1e-4)
        args = ["evaluate"] + self.common + ["--test", str(self.root / "test.jsonl"),
                "--checkpoint", str(self.root / "micro/last.pt"), "--pool", str(self.root / "full/last.pt"),
                "--output", str(self.root / "evaluation"), "--filtered"]
        with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
            evaluate_main()
        result = json.loads((self.root / "evaluation/summary.json").read_text())
        self.assertIn("random_chunk", result)
        self.assertIn("uap_filtered", result)
        self.assertAlmostEqual(result["uap"]["mean_snr_db"], result["pink_noise"]["mean_snr_db"], places=4)

    def test_new_run_refuses_overwriting_previous_checkpoint(self):
        self.train("existing")
        with self.assertRaisesRegex(ValueError, "already contains"):
            self.train("existing")

    def test_constraint_projects_saved_noise_into_target_band(self):
        checkpoint = self.train("constrained", extra=["--frequency-mode", "constraint"])
        noise = checkpoint["chunk_pcm16"]
        frequencies = torch.fft.rfftfreq(len(noise), 1 / 16000)
        spectrum = torch.fft.rfft(noise)
        ratio = spectrum[frequencies > 4000].abs().sum() / spectrum.abs().sum()
        self.assertLess(ratio.item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
