"""Check the platform adapter against its published examples and invalid requests."""
from shared import BASE
import json
from pathlib import Path
import unittest

from service import app, METHOD
from fastapi.testclient import TestClient

PUBLIC = next(p / "public" for p in Path(__file__).resolve().parents
              if (p / "public/methods/n038_audio.json").is_file())
CONFIG = json.loads((PUBLIC / "methods/n038_audio.json").read_bytes())
DATA = (PUBLIC / "samples/n038_audio/input.wav").read_bytes()
CLIENT = TestClient(app)
ORIGIN = {"Origin": "http://localhost:5173"}


def send(params, data=DATA):
    return CLIENT.post("/process", data={"method_id": METHOD, "parameters": json.dumps(params)},
                       files={"input_file": ("input.wav", data, "audio/wav")}, headers=ORIGIN)


class TestPlatform(unittest.TestCase):
    def test_samples(self):
        self.assertIn(METHOD + ".json", json.loads((PUBLIC / "methods/index.json").read_bytes()))
        self.assertEqual(CONFIG["id"], METHOD)
        for case in CONFIG["examples"]:
            resp = send(case["parameters"], (PUBLIC / case["input"]["src"]).read_bytes())
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(resp.headers["access-control-allow-origin"], ORIGIN["Origin"])
            actual = {}
            for item in resp.json()["artifacts"]:
                r = CLIENT.get(item["url"], headers=ORIGIN)
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.headers["access-control-allow-origin"], ORIGIN["Origin"])
                actual[item["filename"]] = r.content
            expected = PUBLIC / case["output"]["src"]
            self.assertEqual(actual.get("received.wav", actual["marked.wav"]), expected.read_bytes())
            report = json.loads(actual["report.json"])
            self.assertTrue(report["exact_image"])
            self.assertEqual(report["errors"], 0)
            self.assertEqual(report["profile"], case["parameters"]["profile"])

    def test_modes(self):
        for entry in CONFIG["parameters"][0]["options"]:
            result = send({"profile": entry["value"], "seed": 130})
            self.assertEqual(result.status_code, 200, result.text)

    def test_errors(self):
        for p in ({"seed": 120}, {"seed": True}, {"profile": "unknown"}, {"condition": "missing"}):
            self.assertEqual(send(p).status_code, 400)
        self.assertEqual(send({}, b"not-wave").status_code, 400)
        self.assertEqual(CLIENT.get("/files/unknown/report.json").status_code, 404)


if __name__ == "__main__":
    unittest.main()
