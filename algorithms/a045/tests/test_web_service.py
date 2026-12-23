"""Stage-4 contract tests for the web service: real HTTP sockets, stub pipeline.

Two things are pinned here.

  1. The transport behaves the way the TA frontend needs it to: one
     synchronous multipart POST, a `{message, artifacts}` body, artifacts that
     are plain GET-able URLs, `{"error": ...}` bodies on failure, and a
     report JSON that survives a strict parser (no bare Infinity/NaN tokens).
  2. The CPU posture from the stage-4 directive is enforced by code, not by
     documentation: input caps, server-side re-derivation of every parameter,
     an opaque task id that ignores the client filename, artefact clean-up and
     exactly one job in the model slot at a time.

These run with the stub pipeline (`A045_PIPELINE=stub`) over a real uvicorn
subprocess, so they exercise the HTTP layer without loading ~800 MB of
checkpoints, and they cannot be mistaken for measurements: every stub response
is labelled in the body, in the message prefix and in the `X-Pipeline` header.
The real-weights regression is tests/test_web_service_real.py.
"""
import io
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from backend.app import Limits, Service, sanitised_upload_name
from backend.errors import JobTimeout, PipelineError
from backend.stub import StubPipeline

REPO = Path(__file__).resolve().parents[1]
SR = 16000
ORIGIN = "http://127.0.0.1:5173"
PREVIEW_ORIGIN = "http://127.0.0.1:4173"
METHOD_IDS = ("audio_seal", "perth", "parallel_ap", "masknet_at_p", "patfm")


def wav_bytes(seconds=2.0, sample_rate=SR, channels=1, subtype="PCM_16"):
    n = int(round(seconds * sample_rate))
    t = np.arange(n) / sample_rate
    data = 0.25 * np.sin(2 * math.pi * 220 * t)
    wave = np.stack([data] * channels, axis=1) if channels > 1 else data.reshape(n, 1)
    buf = io.BytesIO()
    sf.write(buf, wave.astype("float32"), sample_rate, format="WAV", subtype=subtype)
    return buf.getvalue()


def non_finite_paths(node, path="$"):
    found = []
    if isinstance(node, float) and not math.isfinite(node):
        found.append(path)
    elif isinstance(node, dict):
        for key, sub in node.items():
            found += non_finite_paths(sub, f"{path}.{key}")
    elif isinstance(node, list):
        for index, sub in enumerate(node):
            found += non_finite_paths(sub, f"{path}[{index}]")
    return found


def walk_keys(node):
    if isinstance(node, dict):
        for key, sub in node.items():
            yield key
            yield from walk_keys(sub)
    elif isinstance(node, list):
        for sub in node:
            yield from walk_keys(sub)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def make_service(pipeline, **limits):
    """Build a Service without running the FastAPI lifespan."""
    directory = Path(tempfile.mkdtemp(prefix="a045_unit_"))
    service = Service(pipeline, directory, Limits(**limits))
    service.provenance = dict(pipeline.startup())
    service.provenance.setdefault("pipeline_mode", pipeline.name)
    return service


class StubServer:
    """A real uvicorn subprocess running the stub pipeline on the loopback."""

    def __init__(self):
        self.dir = Path(tempfile.mkdtemp(prefix="a045_test_"))
        self.port = free_port()
        child_env = dict(os.environ)
        child_env.update({"A045_PIPELINE": "stub",
                          "A045_ARTEFACT_DIR": str(self.dir),
                          "A045_CORS_ORIGINS": f"{ORIGIN},{PREVIEW_ORIGIN}"})
        self.process = subprocess.Popen(
            [sys.executable, "-m", "backend", "--host", "127.0.0.1",
             "--port", str(self.port), "--log-level", "warning"],
            cwd=str(REPO), env=child_env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True)
        self.base_url = f"http://127.0.0.1:{self.port}"
        deadline = time.time() + 60
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError("stub server exited early:\n" + self.read_output())
            try:
                if httpx.get(self.base_url + "/healthz", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        self.stop()
        raise RuntimeError("stub server did not become ready")

    def read_output(self):
        try:
            return self.process.stdout.read() or ""
        except Exception:
            return "(unreadable)"

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self.process.stdout and not self.process.stdout.closed:
            self.process.stdout.close()
        shutil.rmtree(self.dir, ignore_errors=True)


def json_artifact(body):
    return [item for item in body["artifacts"] if item["kind"] == "json"][0]["url"]


class HttpContractTest(unittest.TestCase):
    """Shares one stub server across the class; the box only pays one boot."""

    @classmethod
    def setUpClass(cls):
        cls.server = StubServer()
        cls.client = httpx.Client(base_url=cls.server.base_url, timeout=120)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.server.stop()

    def submit(self, method_id="patfm", parameters=None, audio=None, filename="clip.wav"):
        files = {"audio": (filename, wav_bytes() if audio is None else audio, "audio/wav")}
        data = {"method_id": method_id}
        if parameters is not None:
            data["parameters"] = json.dumps(parameters)
        return self.client.post("/process", files=files, data=data)

    def report(self, response):
        assert response.status_code == 200, response.text
        return self.client.get(json_artifact(response.json())).json()

    # -- service posture --------------------------------------------------------

    def test_health_advertises_the_five_methods_and_the_caps(self):
        body = self.client.get("/healthz").json()
        self.assertEqual(body["pipeline_mode"], "stub")
        self.assertEqual(body["methods"], list(METHOD_IDS))
        self.assertEqual(body["caliber"], "raw-scores-only")
        self.assertEqual(body["limits"]["concurrent_jobs"], 1)
        self.assertLessEqual(body["limits"]["max_seconds"], 20)
        self.assertFalse(body["busy"])

    def test_stub_is_labeled_everywhere_it_could_be_mistaken_for_inference(self):
        response = self.submit()
        self.assertEqual(response.headers["X-Pipeline"], "stub")
        self.assertIn("[STUB", response.json()["message"])
        report = self.report(response)
        self.assertEqual(report["pipeline_mode"], "stub")
        self.assertIn("未加载任何模型", report["provenance"]["note"])

    # -- the happy path ---------------------------------------------------------

    def test_two_artifacts_are_downloadable_and_the_report_is_strict_json(self):
        response = self.submit("masknet_at_p")
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(sorted(body), ["artifacts", "message"])
        self.assertRegex(response.headers["X-Task-Id"], r"^[0-9a-f]{32}$")
        self.assertEqual([item["kind"] for item in body["artifacts"]], ["audio", "json"])
        for item in body["artifacts"]:
            fetched = self.client.get(item["url"])
            self.assertEqual(fetched.status_code, 200, item["url"])
            self.assertIn("inline", fetched.headers["content-disposition"])
        audio = self.client.get(body["artifacts"][0]["url"])
        info = sf.info(io.BytesIO(audio.content))
        self.assertEqual((info.format, info.samplerate, info.channels), ("WAV", SR, 1))
        raw = self.client.get(body["artifacts"][1]["url"]).text
        report = json.loads(raw, parse_constant=lambda token: (_ for _ in ()).throw(
            ValueError("non-strict JSON token " + token)))
        self.assertEqual(non_finite_paths(report), [])

    def test_every_response_carries_the_four_control_columns_and_no_threshold(self):
        report = self.report(self.submit("parallel_ap"))
        self.assertEqual(sorted(report["scores"]["controls"]),
                         ["A_only", "P_only", "Parallel", "clean"])
        for column in ("clean", "A_only", "P_only", "Parallel"):
            self.assertIn("A", report["scores"]["controls"][column])
            self.assertIn("P", report["scores"]["controls"][column])
        caliber = report["caliber"]
        self.assertFalse(caliber["thresholds_used"])
        self.assertFalse(caliber["rates_reported"])
        self.assertIn("对照列", caliber["statement"])
        self.assertIn("不输出 TPR@1%FPR", caliber["statement"])
        offenders = [key for key in walk_keys(report)
                     if re.search(r"tpr|fpr|threshold_|_threshold|accuracy|recall|precision", key, re.I)]
        self.assertEqual(offenders, [])

    def test_method_caveats_name_the_proxy_score_and_the_historical_weights(self):
        for method_id, needle in [("perth", "代理分数"),
                                  ("masknet_at_p", "不是经过验证的"),
                                  ("patfm", "论文中不存在")]:
            self.assertIn(needle, self.report(self.submit(method_id))["caliber"]["method_caveat"])

    def test_all_five_method_ids_are_accepted_by_the_transport(self):
        for method_id in METHOD_IDS:
            response = self.submit(method_id)
            self.assertEqual(response.status_code, 200, f"{method_id}: {response.text}")
            self.assertEqual(len(response.json()["artifacts"]), 2)

    def test_task_ids_are_unique_and_artefacts_isolated(self):
        first, second = self.submit(), self.submit()
        self.assertNotEqual(first.headers["X-Task-Id"], second.headers["X-Task-Id"])
        urls = {item["url"] for item in first.json()["artifacts"]}
        urls |= {item["url"] for item in second.json()["artifacts"]}
        self.assertEqual(len(urls), 4)

    # -- input validation -------------------------------------------------------

    def test_missing_or_unknown_method_id_is_a_readable_400(self):
        response = self.client.post("/process", files={"audio": ("a.wav", wav_bytes(), "audio/wav")})
        self.assertEqual(response.status_code, 400)
        self.assertIn("method_id", response.json()["error"])
        response = self.submit("mask_net_at_p")
        self.assertEqual(response.status_code, 400)
        self.assertIn("patfm", response.json()["error"])

    def test_missing_audio_and_empty_upload_are_rejected(self):
        response = self.client.post("/process", data={"method_id": "patfm"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("audio", response.json()["error"])
        response = self.submit(audio=b"")
        self.assertEqual(response.status_code, 400)
        self.assertIn("为空", response.json()["error"])

    def test_container_is_judged_by_content_not_by_filename(self):
        for bogus, label in [(b"\x89PNG\r\n\x1a\n" + b"0" * 4096, "clip.wav"),
                             (b"OggS\x00\x02" + b"0" * 4096, "clip.wav"),
                             (b"ID3\x03\x00\x00\x00\x00" + b"0" * 4096, "audio.wav")]:
            response = self.submit(audio=bogus, filename=label)
            self.assertEqual(response.status_code, 400, f"{label}: {response.text}")
            self.assertIn("WAV", response.json()["error"])

    def test_sample_rate_and_length_limits(self):
        response = self.submit(audio=wav_bytes(seconds=0.2))
        self.assertEqual(response.status_code, 400)
        self.assertIn("太短", response.json()["error"])
        response = self.submit(audio=wav_bytes(seconds=21.0))
        self.assertEqual(response.status_code, 400)
        self.assertIn("太长", response.json()["error"])
        response = self.submit(audio=wav_bytes(seconds=2.0, sample_rate=4000))
        self.assertEqual(response.status_code, 400)
        self.assertIn("采样率", response.json()["error"])
        response = self.submit(audio=wav_bytes(seconds=2.0, sample_rate=44100))
        self.assertEqual(response.status_code, 200, response.text)

    def test_stereo_and_odd_rates_are_resampled_to_the_project_frame(self):
        report = self.report(self.submit(audio=wav_bytes(seconds=2.0, sample_rate=44100, channels=2)))
        self.assertEqual(report["input"]["channels_in"], 2)
        self.assertEqual(report["input"]["sample_rate_in"], 44100)
        self.assertAlmostEqual(report["input"]["samples_16k"] / SR, 2.0, delta=0.02)

    def test_non_finite_samples_are_rejected(self):
        wave, rate = sf.read(io.BytesIO(wav_bytes(seconds=2.0, subtype="FLOAT")))
        wave[10] = float("nan")
        buf = io.BytesIO()
        sf.write(buf, wave, rate, format="WAV", subtype="FLOAT")
        response = self.submit(audio=buf.getvalue())
        self.assertEqual(response.status_code, 400)
        self.assertIn("NaN", response.json()["error"])

    def test_oversized_upload_gets_413_not_a_crash(self):
        response = self.submit(audio=wav_bytes(seconds=2.0) + b"\0" * (30 * 1024 * 1024))
        self.assertEqual(response.status_code, 413)
        self.assertIn("MB", response.json()["error"])

    # -- parameter validation ---------------------------------------------------

    def test_parameters_are_rederived_server_side(self):
        for parameters, expect in [(None, 0.5), ({}, 0.5), ({"rho": 0.25}, 0.25)]:
            report = self.report(self.submit("patfm", parameters=parameters))
            self.assertEqual(report["parameters_used"]["rho"], expect)

    def test_bad_parameter_types_and_unknown_keys_are_400(self):
        cases = [({"rho": 1.5}, "rho"), ({"rho": "0.5"}, "rho"), ({"rho": True}, "rho"),
                 ({"smooth_kernel": 4}, "smooth_kernel"), ({"smooth_kernel": 0}, "smooth_kernel"),
                 ({"tonal_offset": 3}, "tonal_offset"),
                 ({"power_match_to_parallel": "yes"}, "power_match_to_parallel"),
                 ({"n_fft": 1024}, "n_fft"),
                 ({"message_bits": "0100"}, "message_bits"),
                 ({"message_bits": "0101010101010102"}, "message_bits")]
        for parameters, needle in cases:
            response = self.submit("patfm", parameters=parameters)
            self.assertEqual(response.status_code, 400, f"{parameters} -> {response.text}")
            self.assertIn(needle, response.json()["error"])

    def test_malformed_parameters_json_is_400(self):
        response = self.client.post("/process",
                                    files={"audio": ("a.wav", wav_bytes(), "audio/wav")},
                                    data={"method_id": "patfm", "parameters": "{rho:0.5}"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("JSON", response.json()["error"])

    def test_unknown_keys_for_non_patfm_methods_are_listed_with_allowed_ones(self):
        response = self.submit("perth", parameters={"rho": 0.5})
        self.assertEqual(response.status_code, 400)
        error = response.json()["error"]
        self.assertIn("rho", error)
        self.assertIn("message_bits", error)

    # -- artefact addressing ----------------------------------------------------

    def test_file_routes_refuse_traversal_and_unknown_ids(self):
        cases = [("nope", "report.json"), ("..%2F..%2Fetc", "passwd"),
                 ("0" * 32, "..%2F..%2Fetc%2Fpasswd"), ("0" * 32, "report_missing.json"),
                 ("0" * 31, "a.wav")]
        for task_id, name in cases:
            response = self.client.get(f"/files/{task_id}/{name}")
            self.assertEqual(response.status_code, 404, f"{task_id}/{name}: {response.text}")

    def test_urls_are_absolute_and_under_the_serving_host(self):
        response = self.submit()
        for item in response.json()["artifacts"]:
            self.assertTrue(item["url"].startswith(self.server.base_url), item["url"])
            self.assertIn("/files/" + response.headers["X-Task-Id"] + "/", item["url"])

    def test_cors_lets_the_dev_frontend_read_artefacts_without_credentials(self):
        response = self.submit()
        url = response.json()["artifacts"][0]["url"]
        fetched = self.client.get(url, headers={"Origin": ORIGIN})
        self.assertEqual(fetched.headers.get("access-control-allow-origin"), ORIGIN)
        self.assertNotIn("access-control-allow-credentials", fetched.headers)

    def test_default_cors_configuration_covers_the_preview_origin(self):
        from backend.settings import CORS_ORIGINS
        self.assertIn("http://127.0.0.1:4173", CORS_ORIGINS)
        self.assertIn("http://localhost:4173", CORS_ORIGINS)

    def test_preview_origin_passes_preflight_and_can_read_artefacts(self):
        response = self.submit()
        url = response.json()["artifacts"][0]["url"]
        headers = {"Origin": PREVIEW_ORIGIN,
                   "Access-Control-Request-Method": "POST",
                   "Access-Control-Request-Headers": "content-type"}
        preflight = self.client.options("/process", headers=headers)
        self.assertEqual(preflight.status_code, 200, preflight.text)
        self.assertEqual(preflight.headers.get("access-control-allow-origin"), PREVIEW_ORIGIN)
        fetched = self.client.get(url, headers={"Origin": PREVIEW_ORIGIN})
        self.assertEqual(fetched.headers.get("access-control-allow-origin"), PREVIEW_ORIGIN)
        rejected = self.client.options("/process", headers={
            "Origin": "http://127.0.0.1:9999",
            "Access-Control-Request-Method": "POST"})
        self.assertEqual(rejected.status_code, 400)

    def test_model_faults_never_leak_a_traceback_and_never_kill_the_service(self):
        response = self.client.post("/process",
                                    files={"audio": ("a.wav", b"garbage", "audio/wav")},
                                    data={"method_id": "patfm"})
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("Traceback", response.text)
        self.assertEqual(self.client.get("/healthz").status_code, 200)

    def test_health_counts_rejected_requests(self):
        before = self.client.get("/healthz").json()["errors"]
        self.client.post("/process", data={"method_id": "nope"})
        self.assertGreater(self.client.get("/healthz").json()["errors"], before)


class ResourcePostureTest(unittest.TestCase):
    """The 2 vCPU / no-swap rules, tested against the service object directly."""

    def test_only_one_job_holds_the_model_slot(self):
        release = threading.Event()
        entered = threading.Event()

        class Slow:
            name = "slow"

            def startup(self):
                return {"pipeline_mode": "slow"}

            def run(self, method_id, x, params, deadline):
                entered.set()
                if not release.wait(10):
                    raise AssertionError("slot was never released")
                return {"waveform": np.zeros(x.shape[-1], dtype="float32"),
                        "sample_rate": SR,
                        "report": {"scores": {"selected": {"A": 0.0, "P": 0.0}},
                                   "objective": {"snr_db": 0.0},
                                   "timings_seconds": {"total": 0.0}}}

        service = make_service(Slow(), queue_wait_s=0.5)
        x, meta = service.decode_audio(wav_bytes(), "a.wav")
        outcome = []

        def worker():
            try:
                outcome.append(("ok", service.run_job("patfm", x, {}, meta, "http://t/")))
            except BaseException as exc:  # noqa: BLE001 - reported below
                outcome.append(("error", exc))

        first = threading.Thread(target=worker)
        first.start()
        self.assertTrue(entered.wait(5))
        with self.assertRaises(PipelineError) as caught:
            service.run_job("patfm", x, {}, meta, "http://t/")
        self.assertEqual(caught.exception.status, 503)
        self.assertIn("一个模型任务", str(caught.exception))
        release.set()
        first.join(20)
        self.assertEqual(outcome[0][0], "ok", str(outcome))
        self.assertFalse(service.slot.locked())
        shutil.rmtree(service.dir, ignore_errors=True)

    def test_cooperative_deadline_raises_job_timeout(self):
        service = make_service(StubPipeline())
        x, meta = service.decode_audio(wav_bytes(), "a.wav")
        try:
            with self.assertRaises(JobTimeout):
                service.pipeline.run("patfm", x, {}, time.time() - 1)
        finally:
            shutil.rmtree(service.dir, ignore_errors=True)

    def test_upload_cap_is_enforced_on_bytes_not_on_claims(self):
        service = make_service(StubPipeline(), max_upload_mb=0.05)
        try:
            with self.assertRaises(PipelineError) as caught:
                service.decode_audio(wav_bytes(seconds=3.0), "a.wav")
            self.assertEqual(caught.exception.status, 413)
        finally:
            shutil.rmtree(service.dir, ignore_errors=True)

    def test_client_filename_is_never_used_as_a_path(self):
        self.assertEqual(sanitised_upload_name("../../../../etc/passwd"), "passwd")
        self.assertEqual(sanitised_upload_name("a\\b\\c.wav"), "c.wav")
        self.assertNotIn("/", sanitised_upload_name("x/../y z.wav"))
        self.assertLessEqual(len(sanitised_upload_name("q" * 500)), 96)
        service = make_service(StubPipeline())
        try:
            x, meta = service.decode_audio(wav_bytes(), "../../../../tmp/evil name.wav")
            self.assertEqual(meta["upload_name"], "evil name.wav")
            result = service.run_job("patfm", x, {}, meta, "http://t/")
            written = sorted(p.name for p in (service.dir / result["task_id"]).iterdir())
            self.assertEqual(len(written), 2)
            self.assertTrue(all("evil" not in name for name in written))
            self.assertTrue(written[0].startswith("patfm_"))
        finally:
            shutil.rmtree(service.dir, ignore_errors=True)

    def test_sweep_deletes_only_expired_task_directories(self):
        service = make_service(StubPipeline(), artefact_ttl_s=0.0, artefact_max_tasks=50)
        try:
            fresh = service.dir / ("a" * 32)
            stale = service.dir / ("b" * 32)
            for path in (fresh, stale):
                path.mkdir()
                (path / "x.wav").write_bytes(b"0")
            stamp = time.time()
            os.utime(fresh, (stamp + 600,) * 2)
            os.utime(stale, (stamp - 7200,) * 2)
            self.assertEqual(service.sweep(), 1)
            self.assertTrue(fresh.is_dir())
            self.assertFalse(stale.exists())
        finally:
            shutil.rmtree(service.dir, ignore_errors=True)

    def test_sweep_trims_the_oldest_once_the_task_cap_is_exceeded(self):
        service = make_service(StubPipeline(), artefact_ttl_s=3600.0, artefact_max_tasks=2)
        try:
            stamp = time.time()
            for offset, name in ((0, "a" * 32), (10, "b" * 32), (20, "c" * 32)):
                path = service.dir / name
                path.mkdir()
                os.utime(path, (stamp + offset,) * 2)
            self.assertEqual(service.sweep(), 1)
            survivors = sorted(p.name for p in service.dir.iterdir())
            self.assertEqual(survivors, ["b" * 32, "c" * 32])
        finally:
            shutil.rmtree(service.dir, ignore_errors=True)

    def test_sweep_ignores_paths_that_are_not_task_directories(self):
        service = make_service(StubPipeline(), artefact_ttl_s=0.0)
        try:
            (service.dir / "keep-me").mkdir()
            (service.dir / "not-a-task-id").write_text("x")
            service.sweep()
            self.assertTrue((service.dir / "keep-me").is_dir())
            self.assertTrue((service.dir / "not-a-task-id").is_file())
        finally:
            shutil.rmtree(service.dir, ignore_errors=True)


class BindSafetyTest(unittest.TestCase):
    def test_stub_refuses_a_non_loopback_bind(self):
        process = subprocess.run([sys.executable, "-m", "backend", "--pipeline", "stub",
                                  "--host", "0.0.0.0", "--port", str(free_port())],
                                 cwd=str(REPO), capture_output=True, text=True, timeout=60,
                                 env=dict(os.environ, A045_PIPELINE="stub"))
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("拒绝启动", process.stdout + process.stderr)

    def test_real_pipeline_refuses_a_routable_bind_without_an_explicit_opt_in(self):
        process = subprocess.run([sys.executable, "-m", "backend", "--host", "0.0.0.0",
                                  "--port", str(free_port())],
                                 cwd=str(REPO), capture_output=True, text=True, timeout=60,
                                 env=dict(os.environ, A045_PIPELINE="real",
                                          A045_ALLOW_PUBLIC="0"))
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("无鉴权", process.stdout + process.stderr)


if __name__ == "__main__":
    unittest.main()
