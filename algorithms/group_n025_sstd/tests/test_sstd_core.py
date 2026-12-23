"""R12-H1: deterministic regression tests using the real SS-TD src modules.

Run from the project root: python -m pytest tests/test_sstd_core.py -q
Uses synthetic fixtures and temporary files only; never accesses results/.
unittest cases are also compatible with pytest.
"""
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.encryption import grp_permutation, ungrp_permutation, encrypt, decrypt
from src.secret_sharing import P, split_secret, recover_secret
from src.gain_compensation import rms, estimate_gain, compensate_gain
from src.metrics import snr, ber, nc, psnr, pixel_accuracy, capacity, entropy, evaluate


def make_watermark():
    rng = np.random.default_rng(2026)
    image = rng.integers(0, 256, (8, 8), dtype=np.uint8)
    image[0, :4] = [0, 1, 254, 255]
    return image


def make_audio():
    rng = np.random.default_rng(1201)
    t = np.arange(8192, dtype=np.float64)
    # Leave headroom for embedding and PCM_16 conversion.
    return (0.09 * np.sin(2 * np.pi * t / 27)
            + 0.06 * np.cos(2 * np.pi * t / 11)
            + 0.035 * rng.uniform(-1, 1, t.size))


class TestEncryption(unittest.TestCase):
    def test_grp_all_control_bytes(self):
        image = np.arange(256, dtype=np.uint8).reshape(16, 16)
        for key in range(256):
            with self.subTest(key=key):
                result = grp_permutation(image, key)
                self.assertEqual(result.shape, image.shape)
                self.assertEqual(result.dtype, np.uint8)
                np.testing.assert_array_equal(np.sort(result.ravel()), image.ravel())
                np.testing.assert_array_equal(ungrp_permutation(result, key), image)

    def test_grp_known_bit_order(self):
        # 10110010 with control 10101010 -> 1101 | 0010 (0xd2).
        # positions [0,2,4,6] then [7,5,3,1].
        actual = grp_permutation(np.array([[0xb2]], dtype=np.uint8), 0xaa)
        self.assertEqual(int(actual[0, 0]), 0xd2)

    def test_xor_and_full_encryption(self):
        image = make_watermark()
        for key1, key2 in [(0, 0), (173, 91), (255, 255)]:
            with self.subTest(key1=key1, key2=key2):
                encrypted = encrypt(image, key1, key2)
                expected = np.bitwise_xor(grp_permutation(image, key1), key2)
                np.testing.assert_array_equal(encrypted, expected)
                np.testing.assert_array_equal(decrypt(encrypted, key1, key2), image)


class TestSecretSharing(unittest.TestCase):
    def test_all_threshold_combinations(self):
        secret = make_watermark().astype(np.uint16)
        secret[0, 0] = 256  # valid GF(257) element, not an 8-bit pixel
        self.assertEqual(P, 257)
        for k in (2, 4):
            shares = split_secret(secret, k=k, n=4, seed=42)
            self.assertEqual(shares.shape, (4, 8, 8))
            self.assertEqual(shares.dtype, np.uint16)
            self.assertTrue(np.all(shares < P))
            for indices in combinations(range(1, 5), k):
                with self.subTest(k=k, indices=indices):
                    restored = recover_secret(shares[np.array(indices)-1], indices, k=k)
                    np.testing.assert_array_equal(restored, secret)

    def test_invalid_threshold_and_secret(self):
        for k, n in [(1, 4), (5, 4), (2, 257)]:
            with self.subTest(k=k, n=n), self.assertRaises(ValueError):
                split_secret(make_watermark(), k=k, n=n)
        for value in (-1, 257):
            with self.subTest(value=value), self.assertRaises(ValueError):
                split_secret(np.array([[value]]), seed=42)

    def test_invalid_recovery_requests(self):
        shares = split_secret(make_watermark(), seed=42)
        for data, indices in [(shares[:1], [1]), (shares[:2], [1, 1]),
                              (shares[:2], [0, 2]), (shares[:2], [1, 257]),
                              (shares[:3], [1, 2])]:
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                recover_secret(data, indices, k=2)


class TestMetrics(unittest.TestCase):
    def test_identical_values(self):
        image = make_watermark()
        audio = make_audio()
        self.assertEqual(ber(image, image), 0.0)
        self.assertAlmostEqual(nc(image, image), 1.0)
        self.assertEqual(pixel_accuracy(image, image), 1.0)
        self.assertEqual(psnr(image, image), float("inf"))
        self.assertEqual(snr(audio, audio), float("inf"))

    def test_known_bit_and_pixel_errors(self):
        a = np.array([0, 255], dtype=np.uint8)
        b = np.array([1, 255], dtype=np.uint8)
        self.assertAlmostEqual(ber(a, b), 1 / 16)
        self.assertAlmostEqual(pixel_accuracy(a, b), 0.5)
        self.assertAlmostEqual(psnr(a, b), 10 * np.log10(255**2 / 0.5))

    def test_known_snr_nc_and_entropy(self):
        x = np.array([1.0, -1.0])
        self.assertAlmostEqual(snr(x, 0.9*x), 20.0)
        self.assertAlmostEqual(nc(np.array([1, 0]), np.array([0, 1])), 0.0)
        self.assertAlmostEqual(entropy(np.arange(256)), 8.0)
        self.assertAlmostEqual(entropy(np.arange(257)), np.log2(257))

    def test_zero_and_invalid_inputs(self):
        self.assertTrue(np.isnan(nc(np.zeros(3), np.ones(3))))
        self.assertEqual(snr(np.zeros(3), np.ones(3)), float("-inf"))
        for function in (snr, ber, nc, psnr, pixel_accuracy):
            with self.subTest(metric=function.__name__), self.assertRaises(ValueError):
                function(np.ones(2), np.ones(3))
        with self.assertRaises(ValueError):
            capacity(make_watermark(), 0)

    def test_capacity_and_summary(self):
        audio = make_audio()
        image = make_watermark()
        sr = 8192
        summary = evaluate(audio, audio, image, image, sr)
        self.assertEqual(summary["Capacity"], 512.0)
        self.assertEqual(summary["BER"], 0.0)
        self.assertAlmostEqual(summary["NC"], 1.0)
        self.assertEqual(summary["PixelAccuracy"], 1.0)
        self.assertEqual(summary["SNR"], float("inf"))
        self.assertEqual(summary["PSNR"], float("inf"))


class TestGain(unittest.TestCase):
    def test_known_rms(self):
        self.assertAlmostEqual(rms([3.0, 4.0]), np.sqrt(12.5))

    def test_positive_gain_compensation(self):
        x = make_audio()
        reference = rms(x)
        for gain in (0.25, 0.5, 0.8, 1.0, 1.2, 1.5):
            with self.subTest(gain=gain):
                corrected, estimated = compensate_gain(gain*x, reference)
                self.assertAlmostEqual(estimated, gain, places=12)
                np.testing.assert_allclose(corrected, x, atol=1e-12, rtol=0)

    def test_invalid_rms_or_silent_reference(self):
        for x in ([], [np.nan], [np.inf]):
            with self.subTest(x=x), self.assertRaises(ValueError):
                rms(x)
        for ref in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                estimate_gain([0.5], ref)
        with self.assertRaises(ValueError):
            estimate_gain(np.zeros(16), 0.1)


class TestTransforms(unittest.TestCase):
    def test_individual_transforms(self):
        from src.transforms import (dwt_transform, idwt_transform, dct_transform,
                                    idct_transform, svd_transform, isvd_transform)
        x = make_audio()[:128]
        a, d = dwt_transform(x)
        np.testing.assert_allclose(idwt_transform(a, d), x, atol=1e-10, rtol=0)
        np.testing.assert_allclose(idct_transform(dct_transform(x)), x, atol=1e-10, rtol=0)
        matrix = x.reshape(8, 16)
        u, s, vt = svd_transform(matrix)
        np.testing.assert_allclose(isvd_transform(u, s, vt), matrix, atol=1e-10, rtol=0)

    def test_matrix_padding_roundtrip(self):
        from src.transforms import vector_to_matrix, matrix_to_vector
        vector = np.arange(19, dtype=np.float64)
        matrix, length = vector_to_matrix(vector, 4)
        self.assertEqual(matrix.shape, (4, 5))
        self.assertEqual(length, 19)
        np.testing.assert_array_equal(matrix_to_vector(matrix, length), vector)

    def test_watermark_roundtrip_with_field_value_256(self):
        from src.transforms import decompose_watermark, reconstruct_watermark
        share = make_watermark().astype(np.uint16)
        share[0, 0] = 256
        restored = reconstruct_watermark(decompose_watermark(share))
        np.testing.assert_allclose(restored, share, atol=1e-8, rtol=0)

    def test_audio_roundtrip_even_and_odd(self):
        from src.transforms import decompose_audio, reconstruct_audio
        for length in (512, 513):
            with self.subTest(length=length):
                x = make_audio()[:length]
                restored = reconstruct_audio(decompose_audio(x, rows=7))
                self.assertEqual(restored.shape, x.shape)
                np.testing.assert_allclose(restored, x, atol=1e-10, rtol=0)


class TestWatermarkIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.embedding import embed_watermark
        cls.image = make_watermark()
        cls.audio = make_audio()
        cls.marked, cls.meta = embed_watermark(
            cls.audio, cls.image, alpha=1.0, k=2, n=4,
            key1=173, key2=91, seed=42
        )

    def assert_restored(self, audio, meta, indices=None):
        from src.extraction import extract_watermark
        image, details = extract_watermark(audio, meta, selected_indices=indices,
                                           return_details=True)
        np.testing.assert_array_equal(image, self.image)
        self.assertEqual(details["invalid_pixel_count"], 0)
        self.assertEqual(ber(self.image, image), 0.0)

    def test_embedding_structure_and_in_memory_combinations(self):
        self.assertEqual(self.marked.shape, self.audio.shape)
        self.assertTrue(np.all(np.isfinite(self.marked)))
        self.assertFalse(np.array_equal(self.marked, self.audio))
        self.assertEqual(len(self.meta["segments"]), 4)
        for segment in self.meta["segments"]:
            self.assertNotIn("S", segment["watermark"])
            start = segment["start"] + segment["used_length"]
            end = segment["end"]
            np.testing.assert_array_equal(self.marked[start:end], self.audio[start:end])
        for indices in combinations(range(1, 5), 2):
            with self.subTest(indices=indices):
                self.assert_restored(self.marked, self.meta, list(indices))

    def test_four_of_four_watermark(self):
        from src.embedding import embed_watermark
        marked, meta = embed_watermark(self.audio, self.image, alpha=1.0,
                                      k=4, n=4, seed=42)
        self.assert_restored(marked, meta, [1, 2, 3, 4])

    def test_metadata_npz_roundtrip(self):
        from src.metadata import save_metadata, load_metadata
        with TemporaryDirectory(prefix="sstd_meta_") as directory:
            path = Path(directory) / "metadata.npz"
            save_metadata(path, self.meta)
            loaded = load_metadata(path)
            for name in ("k", "n", "key1", "key2", "alpha", "audio_length",
                         "watermark_shape"):
                self.assertEqual(loaded[name], self.meta[name])
            for orig, restored in zip(self.meta["segments"], loaded["segments"]):
                for name in ("alpha", "audio_mean", "s_max", "rows", "used_length",
                             "start", "end", "share_index", "wavelet", "segment_length"):
                    self.assertEqual(restored[name], orig[name])
                for name in ("U", "Vt", "a1"):
                    np.testing.assert_array_equal(restored["watermark"][name],
                                                  orig["watermark"][name])
                for name in ("length", "shape", "wavelet"):
                    self.assertEqual(restored["watermark"][name], orig["watermark"][name])
            self.assert_restored(self.marked, loaded)

    def test_wav_pcm16_and_float_roundtrip(self):
        import soundfile as sf
        from src.metadata import save_metadata, load_metadata
        # Ensure this case tests quantization rather than clipping.
        self.assertLess(float(np.max(np.abs(self.marked))), 0.999)
        with TemporaryDirectory(prefix="sstd_audio_") as directory:
            root = Path(directory)
            path = root / "metadata.npz"
            save_metadata(path, self.meta)
            loaded = load_metadata(path)
            for subtype in ("PCM_16", "FLOAT"):
                with self.subTest(subtype=subtype):
                    wav = root / (subtype + ".wav")
                    sf.write(str(wav), self.marked, 16000, subtype=subtype)
                    read, sr = sf.read(str(wav), dtype="float64")
                    self.assertEqual(sr, 16000)
                    self.assertEqual(sf.info(str(wav)).subtype, subtype)
                    self.assertEqual(read.shape, self.marked.shape)
                    self.assert_restored(read, loaded)

    def test_gain_compensation_then_extraction(self):
        reference = rms(self.marked)
        for gain in (0.25, 0.8, 1.0, 1.2, 1.5):
            with self.subTest(gain=gain):
                # Pure positive scaling in memory; no clipping or file quantization.
                corrected, estimated = compensate_gain(self.marked * gain, reference)
                self.assertAlmostEqual(estimated, gain, places=12)
                self.assert_restored(corrected, self.meta)

    def test_invalid_extraction_and_insufficient_capacity(self):
        from src.embedding import embed_watermark
        from src.extraction import extract_watermark
        for indices in ([1], [1, 1], [0, 2], [1, 5]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                extract_watermark(self.marked, self.meta, selected_indices=indices)
        with self.assertRaises(ValueError):
            extract_watermark(self.marked[:-1], self.meta)
        with self.assertRaises(ValueError):
            embed_watermark(self.audio[:32], self.image, k=2, n=4)
        with self.assertRaises(ValueError):
            embed_watermark(self.audio, self.image, alpha=0)


if __name__ == "__main__":
    unittest.main()
