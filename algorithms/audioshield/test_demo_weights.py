"""Run with python -m unittest test_demo_weights in the backend directory."""
import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import demo_weights as demo


class WeightInstallTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("weights/test/model.pth", b"model")
            archive.writestr("weights/other.txt", b"ignore")
        self.bundle = data.getvalue()
        settings = patch.multiple(
            demo, ROOT=self.root, SIZE=len(self.bundle),
            SHA256=hashlib.sha256(self.bundle).hexdigest(),
            HASHES={"test/model.pth": hashlib.sha256(b"model").hexdigest()},
        )
        settings.start()
        self.addCleanup(settings.stop)
        env = patch.dict(os.environ, {"AUDIOSHIELD_WEIGHTS": ""})
        env.start()
        self.addCleanup(env.stop)

    @patch("urllib.request.urlopen")
    def test_retry_then_offline(self, get):
        get.side_effect = [TimeoutError(), io.BytesIO(self.bundle)]
        directory = demo.weights_directory()
        self.assertEqual((directory / "test/model.pth").read_bytes(), b"model")
        self.assertFalse((directory / "other.txt").exists())
        self.assertEqual(demo.weights_directory(), directory)
        self.assertEqual(get.call_count, 2)

    @patch("urllib.request.urlopen")
    def test_corrupt_archive_leaves_no_files(self, get):
        get.side_effect = lambda *args, **kwargs: io.BytesIO(b"x" * len(self.bundle))
        with self.assertRaises(RuntimeError):
            demo.weights_directory()
        self.assertEqual(list((self.root / "weights").iterdir()), [])

    @patch("urllib.request.urlopen")
    def test_custom_directory_never_downloads(self, get):
        os.environ["AUDIOSHIELD_WEIGHTS"] = str(self.root)
        self.assertEqual(demo.weights_directory(), self.root)
        get.assert_not_called()
