import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave
import numpy as np
import torch
from uniap.export_noise import main


class ExportTests(unittest.TestCase):
    def test_pcm_export_repeats_without_normalizing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save({"chunk_pcm16": torch.tensor([1., -2., 3., -4.]), "config": {}}, root / "chunk.pt")
            args = ["export", "--checkpoint", str(root / "chunk.pt"), "--seconds", ".001", "--output", str(root / "noise.wav")]
            with patch.object(sys, "argv", args):
                main()
            with wave.open(str(root / "noise.wav"), "rb") as wav:
                samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
                self.assertEqual(wav.getframerate(), 16000)
            np.testing.assert_array_equal(samples, np.tile([1, -2, 3, -4], 4))
            self.assertEqual(json.loads((root / "noise.json").read_text())["samples"], 16)

    def test_out_of_range_export_fails_instead_of_clipping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save({"chunk_pcm16": torch.tensor([40000.]), "config": {}}, root / "chunk.pt")
            with patch.object(sys, "argv", ["export", "--checkpoint", str(root / "chunk.pt"), "--output", str(root / "noise.wav")]):
                with self.assertRaisesRegex(ValueError, "clip"):
                    main()
            self.assertFalse((root / "noise.wav").exists())


if __name__ == "__main__":
    unittest.main()
