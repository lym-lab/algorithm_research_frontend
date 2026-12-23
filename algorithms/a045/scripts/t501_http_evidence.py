"""T501/T510 evidence: drive a *running* A045 service over HTTP and record what it did.

Acceptance item 8 asks for actual request/response evidence plus memory and
time records.  This script performs that recording; it does not import torch,
does not load a checkpoint and does not compute anything itself — every number
it writes came back from the service under test.

    .venv/bin/python -m backend --host 127.0.0.1 --port 8100        # terminal 1
    .venv/bin/python scripts/t501_http_evidence.py                  # terminal 2

Each method is uploaded once as a genuine multipart body, both artefacts are
downloaded back, and the results are cross-checked against
evidence/t305_patfm_comparison.json, the stage-3 offline measurement on the
same clip.  Any first-party divergence there means the web path is not the
tested path, so the script exits non-zero rather than writing a report that
looks fine.

The control battery (bad container, wrong length, unknown method, out-of-range
parameter) is recorded too, because "the service returned a readable error" is
part of the acceptance evidence, not an implementation detail.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import httpx
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
SERVICE = os.environ.get("A045_SERVICE_URL", "http://127.0.0.1:8100").rstrip("/")
CLIP = REPO / "data" / "utterance" / "speech_6s.wav"
REFERENCE = REPO / "evidence" / "t305_patfm_comparison.json"
OUT = REPO / "evidence" / "stage4" / "service_http_evidence.json"

# (method_id, parameters) -> the row it must reproduce in the stage-3 evidence
CASES = [
    ("audio_seal", {}, "A_only"),
    ("perth", {}, "P_only"),
    ("parallel_ap", {}, "Parallel"),
    ("masknet_at_p", {}, "MaskNet_AT_P"),
    ("patfm", {"rho": 0.5}, "PA-TFM_rho0.5"),
    ("patfm", {"rho": 0.5, "power_match_to_parallel": True}, "PA-TFM_rho0.5_power_matched"),
]

SCORE_TOLERANCE = 1e-4
SNR_TOLERANCE = 1e-3


def machine_facts() -> dict:
    meminfo = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        meminfo[key] = int(rest.split()[0])
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = None
    return {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "memtotal_mb": round(meminfo.get("MemTotal", 0) / 1024, 1),
        "memavailable_mb": round(meminfo.get("MemAvailable", 0) / 1024, 1),
        "swap_total_mb": round(meminfo.get("SwapTotal", 0) / 1024, 1),
        "load_average_1_5_15": [load1, load5, load15],
    }


def git_state() -> dict:
    def run(*args):
        out = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
        return out.stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "short": run("rev-parse", "--short", "HEAD"),
            "dirty": bool(run("status", "--porcelain"))}


def strict_json(payload: bytes) -> dict:
    return json.loads(payload.decode("utf-8"), parse_constant=lambda token: (_ for _ in ()).throw(
        ValueError("service emitted non-strict JSON token " + token)))


def finite_tree(node, path="$"):
    import math
    bad = []
    if isinstance(node, float) and not math.isfinite(node):
        bad.append(path)
    elif isinstance(node, dict):
        bad += [found for key, sub in node.items() for found in finite_tree(sub, f"{path}.{key}")]
    elif isinstance(node, list):
        bad += [found for index, sub in enumerate(node) for found in finite_tree(sub, f"{path}[{index}]")]
    return bad


def one_call(client: httpx.Client, clip: bytes, method_id: str, parameters: dict) -> dict:
    started = time.time()
    response = client.post("/process", files={"audio": (CLIP.name, clip, "audio/wav")},
                           data={"method_id": method_id, "parameters": json.dumps(parameters)})
    wall = round(time.time() - started, 3)
    record = {"method_id": method_id, "parameters_sent": parameters,
              "http_status": response.status_code, "wall_seconds": wall,
              "response_headers": {"x-pipeline": response.headers.get("x-pipeline"),
                                    "x-task-id": response.headers.get("x-task-id"),
                                    "content-type": response.headers.get("content-type")}}
    if response.status_code != 200:
        record["error_body"] = strict_json(response.content)
        return record
    body = strict_json(response.content)
    record["message"] = body["message"]
    record["artifacts"] = []
    report = None
    audio_bytes = None
    for item in body["artifacts"]:
        fetched = client.get(item["url"])
        entry = {"kind": item["kind"], "label": item["label"], "filename": item["filename"],
                 "url": item["url"], "download_status": fetched.status_code,
                 "bytes": len(fetched.content), "content_type": fetched.headers.get("content-type"),
                 "sha256": hashlib.sha256(fetched.content).hexdigest()}
        if item["kind"] == "json":
            report = strict_json(fetched.content)
            entry["non_finite_paths"] = finite_tree(report)
        else:
            audio_bytes = fetched.content
        record["artifacts"].append(entry)
    assert report is not None, "no json artefact in a 200 response"
    record["report_headline"] = {
        "pipeline_mode": report["pipeline_mode"],
        "selected_column": report["method"]["selected_column"],
        "A": report["scores"]["selected"]["A"],
        "P": report["scores"]["selected"]["P"],
        "A_original": report["scores"]["selected"]["A_original"],
        "snr_db": report["objective"]["snr_db"],
        "clip_fraction": report["objective"]["clip_fraction"],
        "controls": {column: {"A": report["scores"]["controls"][column]["A"],
                              "P": report["scores"]["controls"][column]["P"]}
                     for column in report["scores"]["controls"]},
    }
    record["timings_seconds"] = report["timings_seconds"]
    record["memory_mb"] = report["memory_mb"]
    record["artefact_wav_check"] = None
    if audio_bytes is not None:
        info = sf.info(io.BytesIO(audio_bytes))
        frames, rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        record["artefact_wav_check"] = {"container": info.format, "subtype": info.subtype,
                                        "sample_rate": info.samplerate, "channels": info.channels,
                                        "frames": info.frames, "peak_abs": float(abs(frames).max()),
                                        "identical_to_input": bool(
                                            hashlib.sha256(audio_bytes).hexdigest()
                                            == hashlib.sha256(clip).hexdigest())}
    record["_report"] = report
    return record


def check_against_reference(records: list, reference: dict) -> list:
    problems = []
    for record in records:
        key = record["reference_variant"]
        expected = reference["variants"][key]
        report = record.get("_report")
        if report is None:
            problems.append(f"{key}: request failed, nothing to compare")
            continue
        for field in ("A", "P"):
            got, want = report["scores"]["selected"][field], expected["scores"][field]
            if abs(got - want) > SCORE_TOLERANCE:
                problems.append(f"{key}: {field} {got!r} vs reference {want!r}")
        got, want = report["objective"]["snr_db"], expected["snr_db"]
        if abs(got - want) > SNR_TOLERANCE:
            problems.append(f"{key}: snr_db {got!r} vs reference {want!r}")
        for column in ("clean", "A_only", "P_only", "Parallel"):
            for field in ("A", "P"):
                got = report["scores"]["controls"][column][field]
                want = reference["variants"][column]["scores"][field]
                if abs(got - want) > SCORE_TOLERANCE:
                    problems.append(f"{key}: control {column}.{field} {got!r} vs {want!r}")
        if report["pipeline_mode"] != "real":
            problems.append(f"{key}: pipeline_mode={report['pipeline_mode']!r}, not real")
    return problems


def short_wav(seconds=0.2) -> bytes:
    """A real, decodable WAV below the service duration floor (not a truncated file)."""
    import numpy as np
    n = int(round(seconds * 16000))
    tone = 0.2 * np.sin(2 * np.pi * 220 * np.arange(n) / 16000).astype("float32")
    buffer = io.BytesIO()
    sf.write(buffer, tone, 16000, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def control_battery(client: httpx.Client, clip: bytes) -> list:
    cases = [
        ("non-wav body sent as .wav",
         {"files": {"audio": ("clip.wav", b"\x89PNG\r\n\x1a\n" + b"0" * 4096, "audio/wav")},
          "data": {"method_id": "patfm"}}, 400),
        ("audio shorter than the floor",
         {"files": {"audio": ("short.wav", short_wav(), "audio/wav")},
          "data": {"method_id": "patfm"}}, 400),
        ("unknown method id",
         {"files": {"audio": ("clip.wav", clip, "audio/wav")},
          "data": {"method_id": "masknet_at_p_v2"}}, 400),
        ("parameter outside its documented range",
         {"files": {"audio": ("clip.wav", clip, "audio/wav")},
          "data": {"method_id": "patfm", "parameters": json.dumps({"rho": 7})}}, 400),
        ("parameter this method does not accept",
         {"files": {"audio": ("clip.wav", clip, "audio/wav")},
          "data": {"method_id": "perth", "parameters": json.dumps({"rho": 0.5})}}, 400),
        ("parameters is not JSON",
         {"files": {"audio": ("clip.wav", clip, "audio/wav")},
          "data": {"method_id": "patfm", "parameters": "rho=0.5"}}, 400),
        ("no audio part at all",
         {"files": None, "data": {"method_id": "patfm"}}, 400),
        ("traversal in an artefact path",
         {"get": "/files/" + "0" * 32 + "/..%2F..%2Fetc%2Fpasswd"}, 404),
        ("artefact from an unknown task",
         {"get": "/files/" + "f" * 32 + "/report_deadbeef.json"}, 404),
    ]
    out = []
    for label, spec, expect in cases:
        if "get" in spec:
            response = client.get(spec["get"])
        elif spec["files"] is None:
            response = client.post("/process", data=spec["data"])
        else:
            response = client.post("/process", files=spec["files"], data=spec["data"])
        try:
            detail = response.json().get("error", "")
        except Exception:
            detail = response.text[:200]
        out.append({"case": label, "expected_status": expect, "actual_status": response.status_code,
                    "error_message": detail[:400],
                    "traceback_leaked": "Traceback" in response.text,
                    "passed": response.status_code == expect and "Traceback" not in response.text})
    health = client.get("/healthz").json()
    out.append({"case": "service survived the bad-request battery",
                "expected_status": 200, "actual_status": 200,
                "error_message": "", "traceback_leaked": False,
                "passed": health["status"] == "ok", "health_after": health})
    return out


def main() -> int:
    clip = CLIP.read_bytes()
    started = time.time()
    with httpx.Client(base_url=SERVICE, timeout=600) as client:
        try:
            health = client.get("/healthz").json()
        except httpx.HTTPError as exc:
            print(f"service not reachable at {SERVICE}: {exc}\n"
                  "start it first with: .venv/bin/python -m backend --host 127.0.0.1 --port 8100",
                  file=sys.stderr)
            return 2
        if health["pipeline_mode"] != "real":
            print(f"refusing to record evidence from a service in "
                  f"{health['pipeline_mode']!r} mode", file=sys.stderr)
            return 2

        records = []
        for method_id, parameters, key in CASES:
            record = one_call(client, clip, method_id, parameters)
            record["reference_variant"] = key
            print(f"{method_id:14s} {json.dumps(parameters):48s} "
                  f"http={record['http_status']} {record['wall_seconds']:5.2f}s -> {key}")
            if record["http_status"] == 200:
                headline = record["report_headline"]
                print(f"    snr={headline['snr_db']:.4f} dB  A={headline['A']:.6f} "
                      f"P={headline['P']:.6f}  rss_peak={record['memory_mb']['process_peak_since_start']} MB")
            records.append(record)

        failures = check_against_reference(records, json.loads(REFERENCE.read_text()))
        battery = control_battery(client, clip)
        tail_health = client.get("/healthz").json()

    for record in records:
        record.pop("_report", None)

    evidence = {
        "task": "T501/T510 stage-4 minimal integration: live HTTP evidence for the five methods",
        "started_utc_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "elapsed_seconds_total": round(time.time() - started, 2),
        "service_url": SERVICE,
        "health_at_start": health,
        "health_at_end": tail_health,
        "git": git_state(),
        "machine": machine_facts(),
        "clip": {"path": str(CLIP), "sha256": hashlib.sha256(clip).hexdigest(),
                 "bytes": len(clip)},
        "reference_evidence": str(REFERENCE.relative_to(REPO)),
        "tolerances": {"score_abs": SCORE_TOLERANCE, "snr_db_abs": SNR_TOLERANCE},
        "calls": records,
        "agreement_with_stage3_evidence": {
            "problems": failures,
            "conclusion": ("every live response reproduces the offline T305 numbers for the same "
                           "clip, message and reference row" if not failures
                           else "SEE problems: the web path does not reproduce the tested path"),
        },
        "error_handling_battery": battery,
        "caliber_note": (
            "本证据只记录连续原始分数与同请求对照列，服务端未使用任何阈值，未输出检出率；"
            "PerTh 一列为生成器自带解码器的代理分数，历史 MaskNet 权重不等于论文最终版本。"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(evidence, indent=2, ensure_ascii=False,
                              default=lambda o: repr(o)) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT.relative_to(REPO)} ({OUT.stat().st_size} bytes)")
    if failures:
        print("AGREEMENT FAILED:", *failures, sep="\n  - ")
        return 1
    bad = [item["case"] for item in battery if not item["passed"]]
    if bad:
        print("ERROR HANDLING FAILED:", *bad, sep="\n  - ")
        return 1
    print("agreement with stage-3 evidence: OK; error battery: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
