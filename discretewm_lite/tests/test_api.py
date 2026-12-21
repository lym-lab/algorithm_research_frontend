from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from discretewm_lite.api import embed, extract
from discretewm_lite.checkpoint import save_checkpoint
from discretewm_lite.config import ModelConfig
from discretewm_lite.models.model import DiscreteWMLite


class ApiContractTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        config = ModelConfig(
            hidden_dim=16, codebook_dim=8, num_codes=8, num_res_blocks=1,
            transformer_layers=1, transformer_heads=4, transformer_ff_dim=32,
        )
        self.model = DiscreteWMLite(config)
        self.checkpoint = self.root / "stage1.pt"
        save_checkpoint(
            self.checkpoint, self.model, stage=1, step=0,
            manipulator_trained=False, metrics={"purpose": "untrained contract test"},
        )
        time = np.arange(24_000, dtype=np.float32) / 24_000
        samples = (0.1 * np.sin(2 * np.pi * 440 * time) * 32767).astype(np.int16)
        self.input = self.root / "input.wav"
        self.output = self.root / "nested" / "watermarked.wav"
        wavfile.write(self.input, 24_000, samples)

    def tearDown(self):
        self.temp.cleanup()

    def test_embed_and_extract_in_new_process(self):
        result = embed(
            str(self.input), str(self.output), "10110010",
            checkpoint_path=str(self.checkpoint),
        )
        self.assertEqual(result["sample_rate"], 24_000)
        self.assertEqual(result["bit_length"], 8)
        self.assertTrue(self.output.is_file())
        sample_rate, samples = wavfile.read(self.output)
        self.assertEqual(sample_rate, 24_000)
        self.assertEqual(samples.dtype, np.int16)
        self.assertEqual(samples.shape, (24_000,))

        repo = Path(__file__).resolve().parents[2]
        code = (
            "import json; from discretewm_lite.api import extract; "
            f"print(json.dumps(extract({str(self.output)!r}, 8, checkpoint_path={str(self.checkpoint)!r})))"
        )
        env = dict(os.environ, DISCRETEWM_DEVICE="cpu", PYTHONPATH=str(repo))
        completed = subprocess.run(
            [sys.executable, "-c", code], cwd=repo, env=env,
            check=True, capture_output=True, text=True,
        )
        extracted = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertEqual(len(extracted["watermark"]), 8)
        self.assertLessEqual(set(extracted["watermark"]), {"0", "1", "?"})
        self.assertEqual(extracted["position_mode"], "fixed")
        self.assertIsInstance(extracted["confidence"], float)

    def test_invalid_arguments_and_missing_checkpoint(self):
        with self.assertRaises(ValueError):
            embed(str(self.input), str(self.output), "0102", checkpoint_path=str(self.checkpoint))
        with self.assertRaises(ValueError):
            embed(str(self.input), str(self.input), "01", checkpoint_path=str(self.checkpoint))
        with self.assertRaises(NotImplementedError):
            extract(str(self.input), 8, position_mode="unknown", checkpoint_path=str(self.checkpoint))
        with self.assertRaises(FileNotFoundError):
            extract(str(self.input), 8, checkpoint_path=str(self.root / "missing.pt"))


if __name__ == "__main__":
    unittest.main()
