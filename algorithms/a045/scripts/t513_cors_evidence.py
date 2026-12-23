"""T513: reproduce the preview-origin CORS failure and verify the fix.

The "before" block starts a throw-away stub server with the old default
(A045_CORS_ORIGINS=http://127.0.0.1:5173) so the failure is observed rather
than remembered. The "after" block talks to the already-running real service.
"""
from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "evidence" / "stage5" / "cors_repro.json"
PREVIEW_ORIGINS = ("http://127.0.0.1:4173", "http://localhost:4173")
DEV_ORIGIN = "http://127.0.0.1:5173"
UNLISTED_ORIGIN = "http://127.0.0.1:9999"
SERVICE = (os.environ.get("A045_SERVICE_URL") or "http://127.0.0.1:8100").rstrip("/")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wav_bytes(seconds: float = 1.0) -> bytes:
    rate = 16000
    n = int(round(seconds * rate))
    t = np.arange(n) / rate
    wave = 0.2 * np.sin(2 * np.pi * 220 * t)
    buffer = io.BytesIO()
    sf.write(buffer, wave.astype("float32"), rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def wait_health(base: str, process: subprocess.Popen, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError("server exited early: " + (process.stdout.read() or ""))
        try:
            if httpx.get(base + "/healthz", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    raise RuntimeError("server did not become healthy")


def preflight(base: str, origin: str) -> dict:
    headers = {"Origin": origin,
               "Access-Control-Request-Method": "POST",
               "Access-Control-Request-Headers": "content-type"}
    response = httpx.options(base + "/process", headers=headers, timeout=10)
    return {"origin": origin, "status": response.status_code,
            "allow_origin": response.headers.get("access-control-allow-origin"),
            "allow_methods": response.headers.get("access-control-allow-methods"),
            "body": response.text[:200]}


def post_and_fetch_artifact(base: str, origin: str) -> dict:
    files = {"audio": ("t513.wav", wav_bytes(), "audio/wav")}
    data = {"method_id": "audio_seal", "parameters": "{}"}
    response = httpx.post(base + "/process", files=files, data=data,
                          headers={"Origin": origin}, timeout=180)
    result = {"origin": origin, "status": response.status_code,
              "allow_origin": response.headers.get("access-control-allow-origin")}
    if response.status_code != 200:
        result["body"] = response.text[:300]
        return result
    payload = response.json()
    artifacts = payload.get("artifacts") or []
    result["artifacts"] = len(artifacts)
    result["message_head"] = str(payload.get("message", ""))[:120]
    if artifacts:
        url = artifacts[0]["url"]
        fetched = httpx.get(url, headers={"Origin": origin}, timeout=60)
        result["artifact_get"] = {
            "url": url,
            "status": fetched.status_code,
            "content_type": fetched.headers.get("content-type"),
            "content_length": fetched.headers.get("content-length"),
            "bytes": len(fetched.content),
            "allow_origin": fetched.headers.get("access-control-allow-origin"),
        }
    return result


def main() -> None:
    evidence = {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "service_url": SERVICE,
        "old_default": DEV_ORIGIN,
        "fix": {
            "file": "backend/settings.py",
            "default_origins": [
                "http://127.0.0.1:5173", "http://localhost:5173",
                "http://127.0.0.1:4173", "http://localhost:4173",
            ],
        },
        "before_fix": {},
        "after_fix": {},
    }

    port = free_port()
    workdir = Path(tempfile.mkdtemp(prefix="a045_t513_"))
    env = dict(os.environ)
    env.update({
        "A045_PIPELINE": "stub",
        "A045_ARTEFACT_DIR": str(workdir),
        "A045_CORS_ORIGINS": DEV_ORIGIN,
    })
    process = subprocess.Popen(
        [sys.executable, "-m", "backend", "--host", "127.0.0.1",
         "--port", str(port), "--log-level", "warning"],
        cwd=str(REPO), env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True)
    base = f"http://127.0.0.1:{port}"
    try:
        wait_health(base, process)
        evidence["before_fix"] = {
            "server": "throw-away stub with the old default CORS list",
            "port": port,
            "preflight_preview": preflight(base, PREVIEW_ORIGINS[0]),
            "preflight_dev_control": preflight(base, DEV_ORIGIN),
            "post_preview": post_and_fetch_artifact(base, PREVIEW_ORIGINS[0]),
        }
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()

    health = httpx.get(SERVICE + "/healthz", timeout=10)
    evidence["after_fix"]["healthz"] = {
        "status": health.status_code,
        "pipeline_mode": health.json().get("pipeline_mode"),
        "service_version": health.json().get("service_version"),
    }
    evidence["after_fix"]["preflight"] = [preflight(SERVICE, origin)
                                          for origin in PREVIEW_ORIGINS + (DEV_ORIGIN, UNLISTED_ORIGIN)]
    evidence["after_fix"]["post_preview"] = post_and_fetch_artifact(SERVICE, PREVIEW_ORIGINS[0])

    checks = {
        "before_preview_preflight_was_400": evidence["before_fix"]["preflight_preview"]["status"] == 400,
        "before_preview_post_had_no_allow_origin": evidence["before_fix"]["post_preview"].get("allow_origin") is None,
        "after_preview_preflights_are_200": all(
            item["status"] == 200 and item["allow_origin"] == item["origin"]
            for item in evidence["after_fix"]["preflight"][:2]),
        "after_unlisted_origin_still_400": evidence["after_fix"]["preflight"][3]["status"] == 400,
        "after_post_and_artifact_carry_allow_origin": (
            evidence["after_fix"]["post_preview"].get("allow_origin") == PREVIEW_ORIGINS[0]
            and evidence["after_fix"]["post_preview"].get("artifact_get", {}).get("allow_origin") == PREVIEW_ORIGINS[0]),
    }
    evidence["checks"] = checks
    evidence["problems"] = [name for name, passed in checks.items() if not passed]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"problems": evidence["problems"], "checks": checks,
                      "before": evidence["before_fix"]["preflight_preview"],
                      "after": evidence["after_fix"]["preflight"][:2]},
                     ensure_ascii=False, indent=2))
    if evidence["problems"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()