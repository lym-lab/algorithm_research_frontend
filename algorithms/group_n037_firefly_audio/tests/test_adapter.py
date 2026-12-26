"""Exercise the submission using only the public synthetic test file."""
from io import BytesIO
import json
from pathlib import Path
import sys
from time import monotonic
import unittest
import wave

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fireflywm.pipeline import InputError, MAX_BYTES, process_wav, read_pcm
import server

SAMPLE = (ROOT.parents[1] / "public/samples" / server.METHOD_ID / "input.wav").read_bytes()
ORIGIN = "http://127.0.0.1:5173"
DEFAULT = {"seed": 37032, "selection": "stored"}


def encode(samples, rate):
    buf = BytesIO()
    wavfile.write(buf, rate, samples)
    return buf.getvalue()


class PipelineTests(unittest.TestCase):
    def test_firefly_and_roundtrip(self):
        files, report = process_wav(SAMPLE)
        self.assertEqual(report["original_bits"], report["recovered_bits"])
        self.assertEqual(report["correct_bits"], 150)
        self.assertEqual(report["ber_percent"], 0)
        self.assertEqual(report["nc"], 1)
        self.assertGreater(report["snr_db"], 20)
        history = report["optimization_history"]
        self.assertEqual(len(history), 20)
        self.assertEqual(history[-1]["alpha"], report["alpha"])
        self.assertTrue(all(b["fitness"] <= a["fitness"] for a, b in zip(history, history[1:])))
        rate, recovered = wavfile.read(BytesIO(files["watermarked.wav"]))
        self.assertEqual(rate, 16000)
        self.assertEqual(recovered.dtype, np.float32)
        self.assertEqual(len(recovered), 48000)
        self.assertGreater(np.count_nonzero(recovered != read_pcm(SAMPLE)[1]), 0)
        self.assertTrue(files["watermark.png"].startswith(b"\x89PNG"))
        self.assertEqual(json.loads(files["report.json"])["snr_db"], report["snr_db"])

    def test_integer_pcm_widths(self):
        for width in (1, 2, 3, 4):
            buf = BytesIO()
            lo = -(1 << (width * 8 - 1))
            with wave.open(buf, "wb") as f:
                f.setparams((1, width, 8000, 2, "NONE", "not compressed"))
                f.writeframes(b"\x00\x80" if width == 1 else lo.to_bytes(width, "little", signed=True) + bytes(width))
            np.testing.assert_equal(read_pcm(buf.getvalue())[1], [-1, 0])

    def test_reject_bad_audio(self):
        for bad in (b"broken", SAMPLE[:-50], encode(np.zeros((1000, 2), np.int16), 16000),
                    encode(np.zeros(9000, np.int16), 44100), encode(np.zeros(480001, np.int16), 16000),
                    encode(np.zeros(8000, np.float32), 8000), encode(np.zeros(8000, np.int16), 8000),
                    encode(np.ones(12, np.int16), 8000)):
            with self.subTest(size=len(bad)), self.assertRaises(InputError):
                process_wav(bad)


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = server.app.test_client()
        server.results.clear()

    def post(self, data=SAMPLE, params=DEFAULT, method=server.METHOD_ID, origin=ORIGIN):
        body = {"parameters": json.dumps(params), "method_id": method}
        if data is not None:
            body["input_file"] = (BytesIO(data), "测试.wav")
        response = self.client.post("/process", data=body, content_type="multipart/form-data",
                                    headers={"Origin": origin})
        self.addCleanup(response.request.environ["wsgi.input"].close)
        self.addCleanup(response.close)
        return response

    def test_multipart_8khz_reselection_and_streaming(self):
        _, pcm = wavfile.read(BytesIO(SAMPLE))
        response = self.post(encode(pcm[::2], 8000), {"seed": 99, "selection": "reselect"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Access-Control-Allow-Origin"], ORIGIN)
        urls = {a["kind"]: a["url"] for a in response.json["artifacts"]}
        self.assertEqual(set(urls), {"audio", "image", "json"})
        report = self.client.get(urls["json"]).json
        self.assertEqual((report["seed"], report["selection"], report["sample_rate_hz"]), (99, "reselect", 8000))
        out = self.client.get(urls["audio"], headers={"Range": "bytes=0-3", "Origin": ORIGIN})
        self.assertEqual(out.status_code, 206)
        self.assertEqual(out.data, b"RIFF")
        self.assertEqual(out.headers["Access-Control-Allow-Origin"], ORIGIN)
        self.assertEqual(self.client.get(urls["image"]).mimetype, "image/png")

    def test_invalid_requests(self):
        for params in (None, [], {}, {**DEFAULT, "seed": -1}, {**DEFAULT, "seed": True},
                       {**DEFAULT, "seed": 2**31}, {**DEFAULT, "selection": "other"}, {**DEFAULT, "extra": 1}):
            response = self.post(params=params)
            self.assertEqual(response.status_code, 422)
            self.assertTrue(response.json["error"])
        self.assertEqual(self.post(data=None).status_code, 422)
        self.assertEqual(self.post(method="other").status_code, 422)
        self.assertEqual(self.post(data=b"not wav").status_code, 422)
        self.assertEqual(self.post(data=bytes(MAX_BYTES + 1)).status_code, 413)
        self.assertEqual(self.post(origin="https://example.org").status_code, 403)
        self.assertEqual(self.client.post("/process", json={}).status_code, 415)
        self.assertEqual(len(server.results), 0)

    def test_isolation_and_cleanup(self):
        one = self.post().json["artifacts"][0]["url"]
        two = self.post().json["artifacts"][0]["url"]
        self.assertNotEqual(one, two)
        job = one.split("/")[2]
        server.results[job] = (monotonic() - 1, server.results[job][1])
        self.assertEqual(self.client.get(one).status_code, 404)
        self.assertEqual(self.client.get(two).status_code, 200)
        self.assertEqual(self.client.get(two.replace("watermarked.wav", "key.npz")).status_code, 404)
