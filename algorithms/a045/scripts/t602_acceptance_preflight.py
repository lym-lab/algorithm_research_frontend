"""T602: verify the five-method browser acceptance environment is ready.

This is a read-only preflight. It does not run model inference and does not
replace the human listening test: it checks the real service, the preview
build, the five manifests, the six public WAVs, their provenance hashes and
the preview-origin CORS headers. Every item that still needs a human is
listed in BROWSER_ACCEPTANCE.md as PENDING.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]
FRONTEND = Path(os.environ.get("A045_FRONTEND_DIR", "/root/research/a045-frontend"))
SERVICE = (os.environ.get("A045_SERVICE_URL") or "http://127.0.0.1:8100").rstrip("/")
PREVIEW = (os.environ.get("A045_APP_URL") or "http://127.0.0.1:4173").rstrip("/")
OUT = REPO / "evidence" / "stage6" / "t602_preflight.json"
PREVIEW_ORIGIN = "http://127.0.0.1:4173"
UNLISTED_ORIGIN = "http://127.0.0.1:9999"
METHODS = ("audio_seal", "perth", "parallel_ap", "masknet_at_p", "patfm")
SAMPLE_FILES = ("original.wav",) + tuple(f"{method}.wav" for method in METHODS)
CONFIRMED_REPORT = (REPO / "outputs/web/d1bb2cb643694ad98bd08926dbb859f7"
                    / "report_d1bb2cb6.json")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def get(url: str, **kwargs) -> httpx.Response:
    return httpx.get(url, timeout=30, **kwargs)


def summarize_report(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    return {
        "file": str(path.relative_to(REPO)),
        "captured_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        "method_id": report.get("method", {}).get("id"),
        "selected_column": report.get("method", {}).get("selected_column"),
        "upload_name": report.get("input", {}).get("upload_name"),
        "input_sha256": report.get("input", {}).get("sha256"),
        "input_seconds": report.get("input", {}).get("seconds"),
        "scores_selected": report.get("scores", {}).get("selected"),
        "snr_db": report.get("objective", {}).get("snr_db"),
        "total_seconds": report.get("timings_seconds", {}).get("total"),
        "peak_mb": report.get("memory_mb", {}).get("process_peak_since_start"),
        "license_note": "上传文件名指向第三方素材站，未核验再分发许可；"
                        "该次仅证明浏览器调用真实模型、播放与下载链路，不是公开演示样例",
    }


def browser_reports() -> list[dict]:
    reports = []
    for path in sorted(REPO.glob("outputs/web/*/report_*.json"),
                       key=lambda item: item.stat().st_mtime):
        summary = summarize_report(path)
        summary["is_demo_sample_run"] = summary["upload_name"] in ("original.wav",)
        summary["is_synthetic_probe"] = summary["upload_name"] in ("t513.wav",)
        reports.append(summary)
    return reports


def main() -> None:
    checks: dict[str, bool] = {}
    details: dict = {}

    try:
        health = get(SERVICE + "/healthz")
        payload = health.json()
        checks["service_healthz_ok"] = health.status_code == 200 and payload.get("status") == "ok"
        checks["service_pipeline_is_real"] = payload.get("pipeline_mode") == "real"
        checks["service_exposes_five_methods"] = tuple(payload.get("methods") or ()) == METHODS
        details["service"] = {
            "url": SERVICE,
            "status": health.status_code,
            "service_version": payload.get("service_version"),
            "pipeline_mode": payload.get("pipeline_mode"),
            "uptime_s": payload.get("uptime_s"),
            "jobs_completed": payload.get("jobs_completed"),
            "busy": payload.get("busy"),
        }
    except Exception as error:
        checks["service_healthz_ok"] = False
        checks["service_pipeline_is_real"] = False
        checks["service_exposes_five_methods"] = False
        details["service"] = {"url": SERVICE, "error": f"{type(error).__name__}: {error}"}

    try:
        page = get(PREVIEW + "/")
        checks["preview_root_ok"] = page.status_code == 200 and "text/html" in page.headers.get("content-type", "")
        details["preview"] = {
            "url": PREVIEW,
            "status": page.status_code,
            "content_type": page.headers.get("content-type"),
            "bytes": len(page.content),
        }
    except Exception as error:
        checks["preview_root_ok"] = False
        details["preview"] = {"url": PREVIEW, "error": f"{type(error).__name__}: {error}"}

    try:
        index = get(PREVIEW + "/methods/index.json")
        listed = index.json()
        checks["preview_catalog_lists_five_methods"] = (
            index.status_code == 200
            and all(f"{method}.json" in listed for method in METHODS))
        details["catalog_index"] = {"status": index.status_code, "files": listed}
    except Exception as error:
        checks["preview_catalog_lists_five_methods"] = False
        details["catalog_index"] = {"error": f"{type(error).__name__}: {error}"}

    provenance_path = FRONTEND / "public/samples/a045/provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance_files = {item["file"]: item for item in provenance["files"]}
    details["provenance"] = {
        "path": str(provenance_path),
        "authorship": provenance.get("synthesis", {}).get("authorship"),
        "demo_is_synthetic": "本项目合成" in provenance.get("synthesis", {}).get("authorship", ""),
        "known_state": "演示样例仍为本项目合成语音状信号；T601 替换等待许可人声素材",
    }

    manifests = {}
    for method in METHODS:
        public_path = FRONTEND / f"public/methods/{method}.json"
        dist_path = FRONTEND / f"dist/methods/{method}.json"
        manifest = json.loads(public_path.read_text(encoding="utf-8"))
        example = manifest["examples"][0]
        manifests[method] = {
            "id": manifest.get("id"),
            "endpoint": manifest.get("adapter", {}).get("endpoint"),
            "input": example.get("input", {}).get("src"),
            "output": example.get("output", {}).get("src"),
            "dist_matches_public": dist_path.exists()
            and sha256(dist_path.read_bytes()) == sha256(public_path.read_bytes()),
        }
        checks[f"{method}:manifest_id"] = manifest.get("id") == method
        checks[f"{method}:endpoint_matches_service"] = (
            manifest.get("adapter", {}).get("endpoint") == SERVICE + "/process")
        checks[f"{method}:example_input"] = example.get("input", {}).get("src") == "samples/a045/original.wav"
        checks[f"{method}:example_output"] = (
            example.get("output", {}).get("src") == f"samples/a045/{method}.wav")
        checks[f"{method}:preview_build_is_current"] = manifests[method]["dist_matches_public"]
    details["manifests"] = manifests

    samples = {}
    for name in SAMPLE_FILES:
        local_path = FRONTEND / "public/samples/a045" / name
        local = local_path.read_bytes()
        entry = provenance_files.get(name, {})
        record = {
            "local_bytes": len(local),
            "local_sha256": sha256(local),
            "provenance_sha256_matches": entry.get("sha256") == sha256(local),
        }
        try:
            response = get(f"{PREVIEW}/samples/a045/{name}")
            served = response.content
            record.update({
                "http_status": response.status_code,
                "content_type": response.headers.get("content-type"),
                "http_bytes": len(served),
                "http_bytes_equal_source": served == local,
            })
            checks[f"{name}:http_200"] = response.status_code == 200
            checks[f"{name}:served_bytes_equal_source"] = served == local
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
            checks[f"{name}:http_200"] = False
            checks[f"{name}:served_bytes_equal_source"] = False
        checks[f"{name}:provenance_sha"] = record["provenance_sha256_matches"]
        samples[name] = record
    checks["six_sample_files_present"] = all(name in provenance_files for name in SAMPLE_FILES)
    details["samples"] = samples

    try:
        headers = {"Origin": PREVIEW_ORIGIN,
                   "Access-Control-Request-Method": "POST",
                   "Access-Control-Request-Headers": "content-type"}
        allowed = httpx.options(SERVICE + "/process", headers=headers, timeout=10)
        blocked = httpx.options(SERVICE + "/process",
                                headers={**headers, "Origin": UNLISTED_ORIGIN}, timeout=10)
        checks["cors_preview_preflight_200"] = (
            allowed.status_code == 200
            and allowed.headers.get("access-control-allow-origin") == PREVIEW_ORIGIN)
        checks["cors_unlisted_origin_still_400"] = blocked.status_code == 400
        details["cors"] = {
            "preview_origin": PREVIEW_ORIGIN,
            "preview_status": allowed.status_code,
            "preview_allow_origin": allowed.headers.get("access-control-allow-origin"),
            "unlisted_status": blocked.status_code,
        }
    except Exception as error:
        checks["cors_preview_preflight_200"] = False
        checks["cors_unlisted_origin_still_400"] = False
        details["cors"] = {"error": f"{type(error).__name__}: {error}"}

    reports = browser_reports()
    confirmed = summarize_report(CONFIRMED_REPORT) if CONFIRMED_REPORT.exists() else None
    details["confirmed_adhoc_browser_run"] = confirmed
    details["other_web_reports"] = [
        report for report in reports
        if confirmed is None or report["file"] != confirmed["file"]]
    checks["confirmed_adhoc_browser_run_is_real_audio_seal"] = bool(
        confirmed and confirmed.get("method_id") == "audio_seal"
        and confirmed.get("snr_db") is not None)
    checks["confirmed_run_matches_the_user_numbers"] = bool(
        confirmed
        and abs(confirmed["snr_db"] - 29.1624140642373) < 1e-6
        and abs(confirmed["scores_selected"]["A"] - 0.9636772274971008) < 1e-9
        and abs(confirmed["total_seconds"] - 2.8092) < 1e-9)

    evidence = {
        "schema_version": "1.0",
        "task": "T602 五方法浏览器人工验收预检",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "service_url": SERVICE,
        "preview_url": PREVIEW,
        "checks": checks,
        "problems": [name for name, passed in checks.items() if not passed],
        "details": details,
        "manual_items_pending": [
            "五方法演示样例的浏览器播放与试听（BROWSER_ACCEPTANCE.md §3）",
            "五方法真实推理、WAV/JSON 下载与失败提示（BROWSER_ACCEPTANCE.md §4–§6）",
            "用自备许可音频上传一次（BROWSER_ACCEPTANCE.md §7）",
        ],
        "not_run_here": "本脚本不调用 /process、不试听、不判断音质；人工项目一律 PENDING",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"problems": evidence["problems"],
                      "checks": checks,
                      "service": details["service"],
                      "demo_is_synthetic": details["provenance"]["demo_is_synthetic"]},
                     ensure_ascii=False, indent=2))
    if evidence["problems"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()