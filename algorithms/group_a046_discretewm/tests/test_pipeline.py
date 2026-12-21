import io
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
from werkzeug.test import EnvironBuilder

from service import METHOD_ID, create_app
from watermark import embed, extract
from watermark.baseline import SAMPLE_RATE, _write_wav

SAMPLE_DIR = Path(__file__).resolve().parents[3] / "public" / "samples" / METHOD_ID
SOURCE = SAMPLE_DIR / "input.wav"


class WatermarkTest(unittest.TestCase):
    def test_blind_roundtrip_for_both_payload_lengths(self):
        for bits in ("00000101", "00000000101001011111000011000011"):
            with self.subTest(bits=len(bits)), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "encoded.wav"
                embed(SOURCE, output, bits)
                recovered = extract(output, len(bits))
                self.assertTrue(recovered["valid"])
                self.assertEqual(recovered["watermark"], bits)

    def test_failed_embedding_leaves_existing_file_intact(self):
        with tempfile.TemporaryDirectory() as directory:
            silent = Path(directory) / "silence.wav"
            output = Path(directory) / "encoded.wav"
            _write_wav(silent, np.zeros(2 * SAMPLE_RATE))
            output.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "载体不足"):
                embed(silent, output, "10100101")
            self.assertEqual(output.read_bytes(), b"existing")
            self.assertFalse(extract(silent, 8)["valid"])

    def test_original_demo_does_not_validate(self):
        self.assertFalse(extract(SOURCE, 8)["valid"])
        self.assertEqual(extract(SAMPLE_DIR / "watermarked.wav", 8)["watermark"], "10100101")


class HttpTest(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()
        self.origin = "http://127.0.0.1:5173"

    def post_audio(self, content, params):
        with closing(EnvironBuilder(
            path="/api/process",
            method="POST",
            data={
                "input_file": (io.BytesIO(content), "speech.wav", "audio/wav"),
                "method_id": METHOD_ID,
                "parameters": params,
            },
            headers={"Origin": self.origin},
        )) as builder:
            environ = builder.get_environ()
            with environ["wsgi.input"]:
                return self.client.open(environ, buffered=True)

    def test_http_embed_artifacts_and_extract(self):
        response = self.post_audio(SOURCE.read_bytes(), '{"watermark":"00101010"}')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Access-Control-Allow-Origin"], self.origin)
        artifacts = {item["kind"]: item for item in response.json["artifacts"]}
        with self.client.get(artifacts["audio"]["url"], headers={"Range": "bytes=0-15"}) as partial:
            self.assertEqual(partial.status_code, 206)
            self.assertEqual(partial.data[:4], b"RIFF")
        with self.client.get(artifacts["audio"]["url"]) as wav:
            encoded = wav.data
        with self.client.get(artifacts["json"]["url"]) as metadata:
            self.assertTrue(metadata.json["valid"])
            self.assertEqual(metadata.json["watermark"], "00101010")
        extracted = self.post_audio(encoded, json.dumps({"operation": "extract", "bit_length": "8"}))
        self.assertEqual(extracted.status_code, 200)
        self.assertEqual(len(extracted.json["artifacts"]), 1)
        with self.client.get(extracted.json["artifacts"][0]["url"]) as metadata:
            self.assertEqual(metadata.json["watermark"], "00101010")

    def test_invalid_input_is_explained(self):
        bad_audio = self.post_audio(b"not a wave file", "{}")
        self.assertEqual(bad_audio.status_code, 400)
        self.assertIn("WAV", bad_audio.json["error"])
        bad_parameters = self.post_audio(SOURCE.read_bytes(), "[]")
        self.assertEqual(bad_parameters.status_code, 400)
        self.assertIn("JSON", bad_parameters.json["error"])

    def test_unlisted_origin_is_not_allowed(self):
        response = self.client.options("/api/process", headers={"Origin": "https://another.example"})
        self.assertNotIn("Access-Control-Allow-Origin", response.headers)


if __name__ == "__main__":
    unittest.main()
