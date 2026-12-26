"""Unit and sanity tests for core fireflywm building blocks."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fireflywm import bch, transforms

PAYLOAD = tuple(map(int, "".join((ROOT / "assets/watermark.txt").read_text(encoding="utf-8").split())))


class TestTransforms(unittest.TestCase):
    def test_forward_inverse_identity(self):
        rng = np.random.default_rng(42)
        subframes = rng.standard_normal((25, transforms.SIZE))
        reconstructed = transforms.inverse(transforms.forward(subframes))
        max_err = float(np.max(np.abs(subframes - reconstructed)))
        self.assertLess(max_err, 1e-12, f"DCT-DHT roundtrip error too large: {max_err}")

    def test_orthogonality_scaling(self):
        # FORWARD = DHT @ DCT; DCT is orthonormal, unnormalized DHT has DHT^T @ DHT = N * I.
        gram = transforms.FORWARD.T @ transforms.FORWARD
        np.testing.assert_allclose(gram, transforms.SIZE * np.eye(transforms.SIZE), atol=1e-12)


class TestBCH(unittest.TestCase):
    def test_encode_decode_clean(self):
        self.assertEqual(len(PAYLOAD), bch.PAYLOAD)
        cw = bch.encode(PAYLOAD)
        self.assertEqual(len(cw), bch.N)
        decoded, corrected = bch.decode(cw)
        self.assertEqual(decoded, PAYLOAD)
        self.assertEqual(corrected, 0)

    def test_corrects_up_to_46_errors(self):
        cw = list(bch.encode(PAYLOAD))
        rng = np.random.default_rng(123)
        for n_err in (1, 15, 30, bch.T):
            corrupted = cw.copy()
            for pos in rng.choice(bch.N, size=n_err, replace=False):
                corrupted[pos] ^= 1
            decoded, corrected = bch.decode(tuple(corrupted))
            self.assertEqual(decoded, PAYLOAD, f"Failed to recover {n_err} errors")
            self.assertEqual(corrected, n_err)

    def test_fails_beyond_t_errors(self):
        cw = list(bch.encode(PAYLOAD))
        # Flip 60 well-separated bits (well past t=46 bounded-distance radius)
        rng = np.random.default_rng(999)
        for pos in rng.choice(bch.N, size=60, replace=False):
            cw[pos] ^= 1
        _, corrected = bch.decode(tuple(cw))
        self.assertIsNone(corrected)
