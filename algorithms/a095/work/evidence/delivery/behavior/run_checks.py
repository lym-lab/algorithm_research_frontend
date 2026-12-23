#!/usr/bin/env python3
"""Reproduce the A095 service API/queue/timeout checks and archive the output."""
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import requests

ROOT = Path("/root/research/A095-reproduction")
SERVICE = ROOT / "platform" / "service"
SRC = ROOT / "work" / "inputs" / "source_male_4s.wav"
OUT = ROOT / "work" / "evidence" / "delivery" / "behavior"
URL = "http://127.0.0.1:{port}"
PARAMS = '{"projection_preset":"smooth21","diffusion_steps":30}'


def wait_health(port, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            response = requests.get(URL.format(port=port) + "/healthz", timeout=2)
            if response.status_code == 200:
                return response.json()
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"service on {port} did not become healthy")


def start(port, data_dir, extra=None):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "A095_PORT": str(port),
        "A095_HOST": "127.0.0.1",
        "A095_DATA_DIR": str(data_dir),
        "A095_CORS_ORIGINS": "*",
    })
    env.update(extra or {})
    log = open(OUT / f"service-{port}.log", "wb")
    process = subprocess.Popen(
        ["bash", "start.sh"], cwd=str(SERVICE), env=env,
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    wait_health(port)
    return process, log


def stop(process, log, port):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
    log.close()


def post(port, **kwargs):
    return requests.post(URL.format(port=port) + "/process", timeout=kwargs.pop("timeout", 30), **kwargs)


def api_checks(port):
    base = URL.format(port=port)
    cases = []

    def record(name, response):
        try:
            body = response.json()
        except ValueError:
            body = response.text[:300]
        cases.append({"name": name, "status": response.status_code, "body": body})

    record("healthz", requests.get(base + "/healthz", timeout=5))
    record("wrong_method_id", post(port, data={"method_id": "other", "parameters": "{}"},
                                   files={"audio": ("a.wav", SRC.read_bytes(), "audio/wav")}))
    record("bad_parameters_json", post(port, data={"method_id": "a095_voice_anonymization", "parameters": "{bad"},
                                         files={"audio": ("a.wav", SRC.read_bytes(), "audio/wav")}))
    record("unknown_parameter", post(port, data={"method_id": "a095_voice_anonymization", "parameters": '{"foo":1}'},
                                     files={"audio": ("a.wav", SRC.read_bytes(), "audio/wav")}))
    record("steps_out_of_range", post(port, data={"method_id": "a095_voice_anonymization",
                                                   "parameters": '{"diffusion_steps":99}'},
                                      files={"audio": ("a.wav", SRC.read_bytes(), "audio/wav")}))
    record("non_audio_type", post(port, data={"method_id": "a095_voice_anonymization", "parameters": "{}"},
                                  files={"audio": ("a.txt", b"hello", "text/plain")}))
    record("fake_audio_decode", post(port, data={"method_id": "a095_voice_anonymization", "parameters": "{}"},
                                     files={"audio": ("a.wav", b"not-a-real-wav", "audio/wav")}))
    record("missing_file", post(port, data={"method_id": "a095_voice_anonymization", "parameters": "{}"}))
    record("oversized_upload", post(port, data={"method_id": "a095_voice_anonymization", "parameters": "{}"},
                                    files={"audio": ("big.wav", b"\0" * (11 * 1024 * 1024), "audio/wav")}))
    record("empty_upload", post(port, data={"method_id": "a095_voice_anonymization", "parameters": "{}"},
                                files={"audio": ("empty.wav", b"", "audio/wav")}))
    record("unknown_job", requests.get(base + "/api/jobs/nope", timeout=5))
    preflight = requests.options(base + "/process", headers={
        "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"}, timeout=5)
    cases.append({
        "name": "cors_preflight", "status": preflight.status_code,
        "allow_origin": preflight.headers.get("access-control-allow-origin"),
        "allow_methods": preflight.headers.get("access-control-allow-methods"),
    })
    return cases


def curl(out, max_time, port):
    return subprocess.Popen(
        ["curl", "-s", "-o", str(out), "-w", "%{http_code}", "--max-time", str(max_time),
         "-F", "method_id=a095_voice_anonymization", "-F", f"parameters={PARAMS}",
         "-F", f"audio=@{SRC};type=audio/wav", URL.format(port=port) + "/process"],
        stdout=subprocess.PIPE, text=True,
    )


def all_jobs(port):
    response = requests.get(URL.format(port=port) + "/api/jobs", timeout=5)
    response.raise_for_status()
    return response.json()


def wait_terminal(port, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        data = all_jobs(port)
        active = [job for job in data["jobs"] if job["status"] in ("queued", "running")]
        if not active:
            return data
        time.sleep(1)
    return all_jobs(port)


def copy_job_records(data_dir, prefix, target):
    target.mkdir(parents=True, exist_ok=True)
    for job_dir in sorted(Path(data_dir).glob("jobs/*")):
        job_json = job_dir / "job.json"
        if not job_json.exists():
            continue
        destination = target / f"{prefix}_{job_dir.name}"
        shutil.copytree(job_dir, destination, ignore=shutil.ignore_patterns("output"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # Instance A: contract checks, queue-full, disconnect cancellation.
    data_a = Path("/tmp/a095_audit_a")
    process, log = start(8010, data_a)
    try:
        records["api_contract"] = api_checks(8010)
        first = curl("/tmp/a095_audit_a_1.out", 6, 8010)
        time.sleep(2.0)
        second = curl("/tmp/a095_audit_a_2.out", 12, 8010)
        time.sleep(2.0)
        started = time.time()
        third = post(8010, data={"method_id": "a095_voice_anonymization", "parameters": PARAMS},
                     files={"audio": ("source_male_4s.wav", SRC.read_bytes(), "audio/wav")}, timeout=15)
        third_seconds = round(time.time() - started, 2)
        third_body = third.json() if third.headers.get("content-type", "").startswith("application/json") else third.text
        first_code = first.communicate(timeout=30)[0]
        second_code = second.communicate(timeout=30)[0]
        jobs = wait_terminal(8010, 30)
        records["queue_full_and_cancel"] = {
            "third_request_status": third.status_code,
            "third_request_seconds": third_seconds,
            "third_request_body": third_body,
            "first_client_http_code": first_code,
            "second_client_http_code": second_code,
            "jobs": [{k: job.get(k) for k in ("job_id", "status", "phase", "error", "elapsed_seconds")}
                     for job in jobs["jobs"] if job["status"] != "queued"],
            "queue": jobs["queue"],
        }
        copy_job_records(data_a, "a", OUT / "jobs")
    finally:
        stop(process, log, 8010)

    # Instance B: inference job timeout returns 504.
    data_b = Path("/tmp/a095_audit_b")
    process, log = start(8011, data_b, {"A095_JOB_TIMEOUT_SEC": "8", "A095_REQUEST_TIMEOUT_SEC": "60"})
    try:
        started = time.time()
        response = post(8011, data={"method_id": "a095_voice_anonymization", "parameters": PARAMS},
                        files={"audio": ("source_male_4s.wav", SRC.read_bytes(), "audio/wav")}, timeout=90)
        body = response.json() if response.headers.get("content-type", "").startswith("application/json") else response.text
        job = wait_terminal(8011, 20)["jobs"][0]
        records["inference_timeout"] = {
            "status": response.status_code,
            "elapsed_seconds": round(time.time() - started, 2),
            "body": body,
            "job": {k: job.get(k) for k in ("job_id", "status", "phase", "error")},
        }
        copy_job_records(data_b, "b", OUT / "jobs")
    finally:
        stop(process, log, 8011)

    # Instance C: synchronous request wait timeout returns 504 and cancels the job.
    data_c = Path("/tmp/a095_audit_c")
    process, log = start(8012, data_c, {"A095_JOB_TIMEOUT_SEC": "120", "A095_REQUEST_TIMEOUT_SEC": "4"})
    try:
        started = time.time()
        response = post(8012, data={"method_id": "a095_voice_anonymization", "parameters": PARAMS},
                        files={"audio": ("source_male_4s.wav", SRC.read_bytes(), "audio/wav")}, timeout=60)
        body = response.json() if response.headers.get("content-type", "").startswith("application/json") else response.text
        time.sleep(3)
        job = wait_terminal(8012, 20)["jobs"][0]
        records["request_wait_timeout"] = {
            "status": response.status_code,
            "elapsed_seconds": round(time.time() - started, 2),
            "body": body,
            "job": {k: job.get(k) for k in ("job_id", "status", "phase", "error")},
        }
        copy_job_records(data_c, "c", OUT / "jobs")
    finally:
        stop(process, log, 8012)

    leftovers = subprocess.run(
        "ps -eo pid,args | grep -E 'inference_v2|run\\.sh' | grep -v grep",
        shell=True, capture_output=True, text=True,
    ).stdout.strip()
    records["leftover_inference_processes"] = leftovers or "none"
    records["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (OUT / "checks.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(records, ensure_ascii=False, indent=2))
    for path in (data_a, data_b, data_c):
        shutil.rmtree(path, ignore_errors=True)


if __name__ == "__main__":
    main()