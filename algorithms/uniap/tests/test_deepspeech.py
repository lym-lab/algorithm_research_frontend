"""Numeric conversion checks with tiny synthetic weights, never ASR results."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from uniap.deepspeech import MozillaFrontend, DeepSpeech093, reorder_lstm_gates


def fake_checkpoint(path):
    rng = np.random.RandomState(7)
    hidden = 4
    arrays = {"__metadata__": np.array(json.dumps({"architecture": "mozilla-deepspeech-0.9.3"}))}
    for name, n, m in (("layer_1", 494, hidden), ("layer_2", hidden, hidden),
                       ("layer_3", hidden, hidden), ("layer_5", hidden, hidden), ("layer_6", hidden, 3)):
        arrays[name + "/weights"] = rng.normal(0, .1, (n, m)).astype("float32")
        arrays[name + "/bias"] = np.full(m, .1, dtype="float32")
    arrays["lstm/kernel"] = rng.normal(0, .1, (2 * hidden, 4 * hidden)).astype("float32")
    arrays["lstm/bias"] = rng.normal(0, .1, 4 * hidden).astype("float32")
    np.savez(path, **arrays)
    return arrays


class DeepSpeechTests(unittest.TestCase):
    def test_frontend_silence_padding_and_no_batch_leakage(self):
        frontend = MozillaFrontend()
        silence = torch.zeros(1600, requires_grad=True)
        mfcc = frontend.mfcc(silence)
        expected_c0 = np.log(1e-12) * 40 * np.sqrt(2 / 40)
        self.assertAlmostEqual(mfcc[0, 0].item(), expected_c0, places=4)
        self.assertLess(mfcc[:, 1:].abs().max().item(), 1e-4)
        mfcc.sum().backward()
        self.assertTrue(torch.isfinite(silence.grad).all())
        torch.manual_seed(1)
        wave = torch.randn(1900) * 1000
        alone, lengths = frontend(wave[None], torch.tensor([len(wave)]))
        padded = torch.nn.utils.rnn.pad_sequence([wave, torch.randn(4000)], batch_first=True)
        together, batch_lengths = frontend(padded, torch.tensor([1900, 4000]))
        torch.testing.assert_close(alone[0], together[0, :lengths[0]])
        self.assertEqual(batch_lengths[0].item(), 5)

    def test_gate_order_against_independent_tensorflow_equations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.npz"
            arrays = fake_checkpoint(path)
            model = DeepSpeech093(path)
            rng = np.random.RandomState(4)
            x = rng.normal(size=(3, 4)).astype("float32")
            h = np.zeros(4, dtype="float32")
            c = h.copy()
            outputs = []
            sigmoid = lambda a: 1 / (1 + np.exp(-a))
            for step in x:
                i, j, f, o = np.split(np.concatenate((step, h)) @ arrays["lstm/kernel"] + arrays["lstm/bias"], 4)
                c = sigmoid(f) * c + sigmoid(i) * np.tanh(j)
                h = sigmoid(o) * np.tanh(c)
                outputs.append(h.copy())
            actual = model.rnn(torch.from_numpy(x)[None])[0][0].detach().numpy()
            np.testing.assert_allclose(actual, outputs, atol=1e-7)

    def test_ctc_gradient_through_converted_model_and_variable_lengths(self):
        from uniap.model import AcousticModel
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake_checkpoint(root / "weights.npz")
            (root / "alphabet.json").write_text(json.dumps(["a", "b", ""]))
            model = AcousticModel(root / "weights.npz", root / "alphabet.json", backend="deepspeech")
            torch.manual_seed(2)
            wave = (torch.randn(2, 4000) * 500).requires_grad_()
            loss = model.losses(wave, torch.tensor([4000, 2400]), ["ab", "a"]).sum()
            grad, = torch.autograd.grad(loss, wave)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().max().item(), 0)
            self.assertEqual(grad[1, 2400:].abs().sum().item(), 0)
            self.assertTrue(all(not p.requires_grad for p in model.module.parameters()))


if __name__ == "__main__":
    unittest.main()
