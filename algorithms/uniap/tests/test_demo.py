import tempfile
from pathlib import Path
import unittest

import torch

from uniap.demo import discover_checkpoints, prepare_signals, tensor_snr_db


class DemoTests(unittest.TestCase):
    def test_discovers_only_existing_checkpoints(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "outputs/base/seed0/last.pt"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"checkpoint")
            found = discover_checkpoints(root)
            self.assertEqual(list(found), ["Base · seed 0"])
            self.assertEqual(found["Base · seed 0"], target)

    def test_chunk_protocol_prepends_and_uses_reproducible_offset(self):
        wave = torch.tensor([10., 20., 30.])
        chunk = torch.tensor([1., 2.])
        config = {"structure": "chunk", "no_prepend": False, "no_random_shift": False}
        clean, attacked, offset, zero_pad = prepare_signals(wave, chunk, config, offset_seed=1)
        self.assertEqual(clean.tolist(), [0., 0., 10., 20., 30.])
        self.assertEqual((attacked - clean).tolist(), [2., 1., 2., 1., 2.])
        self.assertEqual(offset, 1)
        self.assertEqual(zero_pad, 0)

    def test_audio_length_zero_pads_tail_without_repeating(self):
        wave = torch.tensor([10., 20., 30., 40.])
        chunk = torch.tensor([1., 2.])
        config = {"structure": "audio-length", "no_prepend": True, "no_random_shift": True}
        clean, attacked, offset, zero_pad = prepare_signals(wave, chunk, config)
        self.assertEqual(clean.tolist(), wave.tolist())
        self.assertEqual((attacked - clean).tolist(), [1., 2., 0., 0.])
        self.assertEqual(offset, 0)
        self.assertEqual(zero_pad, 2)

    def test_tensor_snr(self):
        clean = torch.tensor([2., 2.])
        noisy = torch.tensor([3., 3.])
        self.assertAlmostEqual(tensor_snr_db(clean, noisy), 6.020599913, places=6)


if __name__ == "__main__":
    unittest.main()
