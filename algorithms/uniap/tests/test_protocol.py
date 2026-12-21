import json
from pathlib import Path
import tempfile
import unittest
import torch
from uniap.protocol import band_limit, rir_convolve, metrics, summarize, check_test_separation, file_hash


class ProtocolTests(unittest.TestCase):
    def test_filter_passband_stopband_and_gradient(self):
        time = torch.arange(16000) / 16000
        low, high = torch.sin(2 * torch.pi * 1000 * time), torch.sin(2 * torch.pi * 6000 * time)
        wave = (low + high).requires_grad_()
        actual = band_limit(wave)
        torch.testing.assert_close(actual, low, atol=.003, rtol=.003)
        actual.square().sum().backward()
        self.assertTrue(torch.isfinite(wave.grad).all())

    def test_content_leak_detection_survives_renamed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "copied.wav"
            path.write_bytes(b"identical waveform contents")
            config = {"train_identity": {"train": {"audio_sha256": file_hash(path), "text": "hello"}}}
            with self.assertRaisesRegex(ValueError, "overlaps"):
                check_test_separation(config, [{"id": "renamed-test", "audio": str(path)}])

    def test_corpus_metrics_are_not_utterance_averages(self):
        records = []
        for reference, hypothesis in (("a", "b"), ("abcdefghi", "abcdefghi")):
            records.append({"condition": "uap", "snr_db": 20., **metrics(reference, hypothesis)})
        result = summarize(records)["uap"]
        self.assertAlmostEqual(result["corpus_cer"], .1)
        self.assertAlmostEqual(result["mean_utterance_cer"], .5)
        self.assertAlmostEqual(result["jsr_strict_cer_gt_0_5"], .5)

    def test_causal_rir_gradient(self):
        wave = torch.tensor([1., 2., 3.], requires_grad=True)
        result = rir_convolve(wave, torch.tensor([1., .5]))
        torch.testing.assert_close(result, torch.tensor([1., 2.5, 4.]))
        result.sum().backward()
        torch.testing.assert_close(wave.grad, torch.tensor([1.5, 1.5, 1.]))


if __name__ == "__main__":
    unittest.main()
