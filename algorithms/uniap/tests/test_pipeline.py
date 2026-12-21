"""Synthetic integration check, never an ASR accuracy or reproduction test."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave
from array import array
import sys
import torch
import torch.nn.functional as F

from uniap.model import AcousticModel
from uniap.train import main as train_main
from uniap.evaluate import main as evaluate_main


class SyntheticAcousticModel(torch.nn.Module):
    def forward(self, waves, lengths):
        z = F.avg_pool1d(waves.unsqueeze(1), 80, 80).squeeze(1) / 1000.0
        return torch.stack((z, -z, torch.zeros_like(z)), dim=-1), lengths // 80


class PipelineTests(unittest.TestCase):
    def test_train_save_restore_evaluate_and_acoustic_gradient(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path, alphabet = root / "synthetic.pt", root / "alphabet.json"
            torch.jit.script(SyntheticAcousticModel()).save(str(model_path))
            alphabet.write_text(json.dumps(["a", "b", ""]))
            for split in ("train", "test"):
                level = 100 if split == "train" else 110
                pcm = array("h", [level if (i // 80) % 2 else -level for i in range(1600)])
                if sys.byteorder != "little":
                    pcm.byteswap()
                with wave.open(str(root / f"{split}.wav"), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    wav.writeframes(pcm.tobytes())
                (root / f"{split}.jsonl").write_text(json.dumps({"id": split, "audio": f"{split}.wav", "text": "ab"}) + "\n")
            model = AcousticModel(model_path, alphabet)
            inputs = torch.randn(1, 1600, requires_grad=True)
            acoustic_gradient, = torch.autograd.grad(model.losses(inputs, torch.tensor([1600]), ["ab"]).sum(), inputs)
            self.assertGreater(acoustic_gradient.abs().max().item(), 0)
            common = ["--model", str(model_path), "--alphabet", str(alphabet), "--input-scale", "pcm16"]
            with patch.object(sys, "argv", ["train"] + common + ["--train", str(root / "train.jsonl"), "--output", str(root / "run"), "--max-epochs", "1"]), contextlib.redirect_stdout(io.StringIO()):
                train_main()
            checkpoint = torch.load(root / "run/last.pt", weights_only=True)
            self.assertEqual(checkpoint["chunk_pcm16"].shape, (8000,))
            with patch.object(sys, "argv", ["evaluate"] + common + ["--test", str(root / "test.jsonl"), "--checkpoint", str(root / "run/last.pt"), "--output", str(root / "evaluation")]), contextlib.redirect_stdout(io.StringIO()):
                evaluate_main()
            summary = json.loads((root / "evaluation/summary.json").read_text())
            self.assertEqual(summary["uap"]["samples"], 1)
            self.assertAlmostEqual(summary["uap"]["mean_snr_db"], summary["white_noise"]["mean_snr_db"], places=4)


if __name__ == "__main__":
    unittest.main()
