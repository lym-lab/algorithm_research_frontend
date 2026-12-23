"""Stage-4 real-weights regression: the HTTP service must reproduce T305.

This is the file that answers "所有算法必须调用真实模型，不能使用 Mock 结果冒充推理".
It boots the service with `A045_PIPELINE=real`, sends one genuine multipart
upload per method over a real socket, and compares every returned score against
evidence/t305_patfm_comparison.json — the author's own residual construction,
the same clip and the same 16-bit message.  Agreement there means the web
layer introduced no arithmetic of its own; disagreement means it did.

It is opt-in because one boot loads ~800 MB of checkpoints on a 2 vCPU / 3.6 GiB
box:

    A045_RUN_REAL_TESTS=1 .venv/bin/python -m unittest tests.test_web_service_real

Tolerances are 1e-4 on scores and 1e-3 dB on SNR.  CPU inference here is
deterministic, so the slack only absorbs a library upgrade, not noise.
"""
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]
EVIDENCE = REPO / "evidence" / "t305_patfm_comparison.json"
CLIP = REPO / "data" / "utterance" / "speech_6s.wav"
NEEDED = [REPO / "weights/converted/generator_base.restricted.pt",
          REPO / "weights/converted/detector_base.restricted.pt",
          REPO / "weights/generator.pt", REPO / "weights/detector.pt",
          REPO / "weights/masknet.pt"]

# method_id + request parameters -> the row in the T305 evidence file
CASES = [
    ("audio_seal", {}, "A_only"),
    ("perth", {}, "P_only"),
    ("parallel_ap", {}, "Parallel"),
    ("masknet_at_p", {}, "MaskNet_AT_P"),
    ("patfm", {"rho": 0.5}, "PA-TFM_rho0.5"),
    ("patfm", {"rho": 0.5, "power_match_to_parallel": True}, "PA-TFM_rho0.5_power_matched"),
    ("patfm", {"rho": 0.0}, "PA-TFM_rho0"),
    ("patfm", {"rho": 1.0}, "PA-TFM_rho1"),
]

SCORE_FLOOR = 1e-4
SNR_FLOOR = 1e-3


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@unittest.skipUnless(os.environ.get("A045_RUN_REAL_TESTS") == "1",
                     "set A045_RUN_REAL_TESTS=1 to load the checkpoints (~800 MB)")
@unittest.skipUnless(EVIDENCE.is_file() and CLIP.is_file() and all(p.is_file() for p in NEEDED),
                     "reference evidence or restricted checkpoints are absent")
class RealServiceTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.evidence = json.loads(EVIDENCE.read_text())
        cls.variants = cls.evidence["variants"]
        cls.clip = CLIP.read_bytes()
        assert sha256(CLIP) == cls.evidence["audio"]["sha256"], \
            "the reference evidence no longer describes this clip"
        cls.dir = Path(tempfile.mkdtemp(prefix="a045_real_"))
        cls.port = free_port()
        env = dict(os.environ)
        env.update({"A045_PIPELINE": "real", "A045_ARTEFACT_DIR": str(cls.dir)})
        cls.process = subprocess.Popen(
            [sys.executable, "-m", "backend", "--host", "127.0.0.1", "--port", str(cls.port),
             "--log-level", "warning"],
            cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.client = httpx.Client(base_url=cls.base_url, timeout=600)
        deadline = time.time() + 300
        while time.time() < deadline:
            if cls.process.poll() is not None:
                raise RuntimeError("real server exited during boot:\n" + cls.process.stdout.read())
            try:
                if cls.client.get("/healthz").json().get("pipeline_mode") == "real":
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1.0)
        else:
            raise RuntimeError("real server never reported pipeline_mode=real")

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        if cls.process.poll() is None:
            cls.process.terminate()
            try:
                cls.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                cls.process.kill()
        if cls.process.stdout and not cls.process.stdout.closed:
            cls.process.stdout.close()
        shutil.rmtree(cls.dir, ignore_errors=True)

    # -- helpers ---------------------------------------------------------------

    def run_method(self, method_id, parameters):
        response = self.client.post("/process",
                                    files={"audio": (CLIP.name, self.clip, "audio/wav")},
                                    data={"method_id": method_id,
                                          "parameters": json.dumps(parameters)})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["X-Pipeline"], "real")
        body = response.json()
        url = [item for item in body["artifacts"] if item["kind"] == "json"][0]["url"]
        report = self.client.get(url).json()
        self.assertEqual(report["pipeline_mode"], "real")
        return body, report

    # -- the regression itself -------------------------------------------------

    def test_every_method_reproduces_the_t305_scores_and_objectives(self):
        for method_id, parameters, key in CASES:
            with self.subTest(method=(method_id, parameters)):
                _, report = self.run_method(method_id, parameters)
                expected = self.variants[key]
                self.assertEqual(sorted(report["scores"]["controls"]),
                                 ["A_only", "P_only", "Parallel", "clean"])
                for field in ("A", "P"):
                    self.assertAlmostEqual(report["scores"]["selected"][field],
                                           expected["scores"][field], delta=SCORE_FLOOR)
                self.assertAlmostEqual(report["objective"]["snr_db"],
                                       expected["snr_db"], delta=SNR_FLOOR)
                self.assertAlmostEqual(report["objective"]["residual_power"],
                                       expected["residual_power"], delta=1e-9)
                self.assertEqual(report["objective"]["clip_fraction"],
                                 expected["clip_fraction"])

    def test_control_columns_reproduce_the_reference_columns(self):
        _, report = self.run_method("masknet_at_p", {})
        for column in ("clean", "A_only", "P_only", "Parallel"):
            with self.subTest(column=column):
                expected = self.variants[column]["scores"]
                for field in ("A", "P"):
                    self.assertAlmostEqual(report["scores"]["controls"][column][field],
                                           expected[field], delta=SCORE_FLOOR)

    def test_router_mask_statistics_match_the_a20_measurement(self):
        _, report = self.run_method("masknet_at_p", {})
        for channel in ("channel_A", "channel_P"):
            self.assertAlmostEqual(report["masks"][channel]["mean"],
                                   self.variants["MaskNet_AT_P"]["mask"][channel]["mean"],
                                   delta=SCORE_FLOOR)
        # the historical router is ~saturated on both channels: that is the point
        self.assertGreater(report["masks"]["channel_P"]["mean"], 0.999)

    def test_patfm_mask_statistics_match_the_t305_measurement(self):
        _, report = self.run_method("patfm", {"rho": 0.5})
        reference = self.variants["PA-TFM_rho0.5"]["mask"]
        for channel in ("channel_A", "channel_P"):
            self.assertAlmostEqual(report["masks"][channel]["mean"],
                                   reference[channel]["mean"], delta=SCORE_FLOOR)
        self.assertAlmostEqual(report["masks"]["sum_mean"], reference["sum_mean"],
                               delta=SCORE_FLOOR)

    def test_provenance_names_the_exact_checkpoints_used_by_the_evidence(self):
        body, report = self.run_method("audio_seal", {})
        recorded = self.evidence["weights_sha256"]
        shipped = {Path(path).name: digest for path, digest in
                   report["provenance"]["weights_sha256"].items()}
        for name, logical in [("generator_base.restricted.pt", "generator"),
                              ("detector_base.restricted.pt", "detector"),
                              ("generator.pt", "adapted_generator"),
                              ("detector.pt", "adapted_detector"),
                              ("masknet.pt", "masknet")]:
            self.assertEqual(shipped.get(name), recorded[logical], name)
        self.assertEqual(report["provenance"]["upstream"]["commit"], "cebe3e6")
        self.assertEqual(report["input"]["sha256"], sha256(CLIP))
        self.assertEqual(report["parameters_used"]["message_bits"], self.evidence["message_bits"])

    def test_the_same_request_twice_gives_the_same_numbers(self):
        first = self.run_method("parallel_ap", {})[1]
        second = self.run_method("parallel_ap", {})[1]
        self.assertEqual(first["scores"], second["scores"])
        self.assertEqual(first["objective"], second["objective"])
        self.assertNotEqual(first["task_id"], second["task_id"])

    def test_output_audio_is_a_real_watermarked_file_not_the_input(self):
        body, report = self.run_method("patfm", {"rho": 0.5})
        url = [item for item in body["artifacts"] if item["kind"] == "audio"][0]["url"]
        fetched = self.client.get(url)
        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(len(fetched.content), len(self.clip))
        self.assertNotEqual(hashlib.sha256(fetched.content).hexdigest(), sha256(CLIP))
        self.assertGreater(report["objective"]["residual_power"], 0.0)

    def test_one_job_stays_inside_the_cpu_and_time_budget_of_this_box(self):
        for method_id, parameters, key in CASES[:4]:
            started = time.time()
            _, report = self.run_method(method_id, parameters)
            self.assertLess(time.time() - started, 120, method_id)
            self.assertLess(report["memory_mb"]["process_peak_since_start"], 1600.0,
                            f"{method_id} exceeded the 3.6 GiB host")
            self.assertLess(report["timings_seconds"]["total"], 60.0, method_id)

    def test_failure_modes_on_the_real_pipeline_are_readable_not_crashes(self):
        response = self.client.post("/process",
                                    files={"audio": (CLIP.name, b"not a wav", "audio/wav")},
                                    data={"method_id": "patfm"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("WAV", response.json()["error"])
        self.assertEqual(self.client.get("/healthz").json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
