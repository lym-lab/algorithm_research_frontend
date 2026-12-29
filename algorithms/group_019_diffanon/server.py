"""HTTP adapter between the course frontend and DiffAnon inference.

Run from this directory with::

    python -m uvicorn server:app --host 127.0.0.1 --port 8000

The service deliberately exposes only the course-scale base checkpoint. The
hierarchical, leakage-attribution and dialogue extensions remain available via
their dedicated command-line entry points and checked example artifacts.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
import wave
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse


METHOD_ID = "group_019_diffanon"
ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "models_manifest.json"
MODEL_ROOT = Path(os.environ.get("DIFFANON_MODEL_DIR", ROOT / "models" / "base")).resolve()
OUTPUT_ROOT = Path(os.environ.get("DIFFANON_OUTPUT_DIR", ROOT / "outputs")).resolve()
MAX_AUDIO_BYTES = int(os.environ.get("DIFFANON_MAX_AUDIO_MB", "25")) * 1024 * 1024
INFERENCE_TIMEOUT = int(os.environ.get("DIFFANON_TIMEOUT_SECONDS", "900"))
OUTPUT_TTL = int(os.environ.get("DIFFANON_OUTPUT_TTL_SECONDS", "3600"))
MAX_CONCURRENCY = max(1, int(os.environ.get("DIFFANON_MAX_CONCURRENCY", "1")))
DEVICE = os.environ.get("DIFFANON_DEVICE", "").strip()
ALLOWED_ORIGINS = [
    item.strip()
    for item in os.environ.get(
        "DIFFANON_CORS_ORIGINS",
        "http://127.0.0.1:5173,http://localhost:5173",
    ).split(",")
    if item.strip()
]

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
_inference_slots = asyncio.Semaphore(MAX_CONCURRENCY)
_job_pattern = re.compile(r"^[0-9a-f]{32}$")
_result_files = {
    "anonymous.wav": ("audio/wav", "diffanon_anonymous.wav"),
    "report.json": ("application/json", "diffanon_report.json"),
}

app = FastAPI(
    title="DiffAnon course demonstration service",
    version="1.0.0",
    description="Synchronous WAV anonymization endpoint for the algorithm research frontend.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(HTTPException)
async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
    """Return the error shape consumed by the course frontend."""

    return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_status() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    missing: list[str] = []
    invalid: list[str] = []
    for name, expected in manifest["files"].items():
        path = MODEL_ROOT / name
        if not path.is_file():
            missing.append(name)
            continue
        if path.stat().st_size != int(expected["bytes"]) or _sha256(path) != expected["sha256"]:
            invalid.append(name)
    return {
        "ready": not missing and not invalid,
        "model_dir": str(MODEL_ROOT),
        "version": manifest["version"],
        "missing": missing,
        "invalid": invalid,
    }


def _number(value: Any, name: str, minimum: float, maximum: float, integer: bool = False):
    if isinstance(value, bool):
        raise HTTPException(422, f"参数 {name} 必须是数字。")
    try:
        result = int(value) if integer else float(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, f"参数 {name} 必须是{'整数' if integer else '数字'}。") from exc
    if integer and isinstance(value, float) and not value.is_integer():
        raise HTTPException(422, f"参数 {name} 必须是整数。")
    if result < minimum or result > maximum:
        raise HTTPException(422, f"参数 {name} 应在 {minimum} 至 {maximum} 之间。")
    return result


def parse_parameters(raw: str) -> dict[str, int | float]:
    try:
        values = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(422, "parameters 不是有效 JSON。") from exc
    if not isinstance(values, dict):
        raise HTTPException(422, "parameters 必须是 JSON 对象。")
    allowed = {"prosody_guidance", "steps", "seed"}
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise HTTPException(422, f"不支持的参数：{', '.join(unknown)}。")
    return {
        "prosody_guidance": _number(values.get("prosody_guidance", 0.5), "prosody_guidance", 0, 2),
        "steps": _number(values.get("steps", 32), "steps", 4, 100, integer=True),
        "seed": _number(values.get("seed", 23), "seed", 0, 2147483647, integer=True),
    }


def _cleanup_expired_jobs() -> None:
    cutoff = time.time() - OUTPUT_TTL
    root = OUTPUT_ROOT.resolve()
    for candidate in OUTPUT_ROOT.iterdir():
        resolved = candidate.resolve()
        if (
            candidate.is_dir()
            and resolved.parent == root
            and _job_pattern.fullmatch(candidate.name)
            and candidate.stat().st_mtime < cutoff
        ):
            shutil.rmtree(resolved, ignore_errors=True)


def _duration(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as wav:
            return round(wav.getnframes() / wav.getframerate(), 4)
    except (wave.Error, ZeroDivisionError):
        return None


def _run_inference(source: Path, output: Path, parameters: dict[str, int | float]) -> str:
    command = [
        sys.executable,
        str(ROOT / "anonymize_wav.py"),
        "--source",
        str(source),
        "--pseudo-pool",
        str(MODEL_ROOT / "pseudo_pool.npz"),
        "--codec",
        str(MODEL_ROOT / "codec.pt"),
        "--mpm",
        str(MODEL_ROOT / "mpm.pt"),
        "--speaker",
        str(MODEL_ROOT / "speaker.pt"),
        "--diffusion",
        str(MODEL_ROOT / "diffusion.pt"),
        "--prosody-guidance",
        str(parameters["prosody_guidance"]),
        "--steps",
        str(parameters["steps"]),
        "--seed",
        str(parameters["seed"]),
        "--output",
        str(output),
    ]
    if DEVICE:
        command.extend(["--device", DEVICE])
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=INFERENCE_TIMEOUT,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "未知推理错误").strip()[-1200:]
        raise RuntimeError(detail)
    if not output.is_file() or output.stat().st_size < 44:
        raise RuntimeError("推理结束但没有产生有效 WAV。")
    return completed.stdout.strip()[-1200:]


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "method_id": METHOD_ID, **model_status()}


@app.post("/process")
async def process_audio(
    audio: UploadFile = File(...),
    method_id: str = Form(...),
    parameters: str = Form("{}"),
) -> dict[str, Any]:
    if method_id != METHOD_ID:
        raise HTTPException(400, f"method_id 必须是 {METHOD_ID}。")
    if audio.content_type and audio.content_type not in {"audio/wav", "audio/x-wav", "audio/wave"}:
        raise HTTPException(415, "目前只接受 WAV 音频。")
    values = parse_parameters(parameters)
    status = model_status()
    if not status["ready"]:
        raise HTTPException(
            503,
            "模型尚未准备完成；请运行 prepare_models.py。"
            f" 缺失：{status['missing']}，校验失败：{status['invalid']}。",
        )
    payload = await audio.read(MAX_AUDIO_BYTES + 1)
    await audio.close()
    if len(payload) > MAX_AUDIO_BYTES:
        raise HTTPException(413, f"WAV 不能超过 {MAX_AUDIO_BYTES // (1024 * 1024)} MB。")
    if len(payload) < 44 or payload[:4] != b"RIFF" or payload[8:12] != b"WAVE":
        raise HTTPException(415, "文件不是有效的 RIFF/WAVE 音频。")

    _cleanup_expired_jobs()
    job_id = uuid.uuid4().hex
    job_dir = OUTPUT_ROOT / job_id
    job_dir.mkdir(parents=False, exist_ok=False)
    source_path = job_dir / "input.wav"
    output_path = job_dir / "anonymous.wav"
    report_path = job_dir / "report.json"
    source_path.write_bytes(payload)
    started = time.perf_counter()
    try:
        async with _inference_slots:
            log_tail = await asyncio.to_thread(_run_inference, source_path, output_path, values)
        elapsed = round(time.perf_counter() - started, 3)
        safe_name = re.sub(r"[^\w. -]", "_", Path(audio.filename or "input.wav").name)[:128]
        report = {
            "method_id": METHOD_ID,
            "job_id": job_id,
            "input_filename": safe_name,
            "parameters": values,
            "elapsed_seconds": elapsed,
            "output_duration_seconds": _duration(output_path),
            "model_version": status["version"],
            "inference_log_tail": log_tail,
            "scope": "课程合成模型机制演示，不等同于真实语音隐私保证。",
        }
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except subprocess.TimeoutExpired:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(504, "匿名化处理超时，请缩短音频或减少采样步数。")
    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(500, f"匿名化处理失败：{str(exc)[:1200]}") from exc

    return {
        "message": "DiffAnon 匿名化处理完成。",
        "artifacts": [
            {
                "kind": "audio",
                "label": "匿名化 WAV",
                "filename": "diffanon_anonymous.wav",
                "url": f"/files/{job_id}/anonymous.wav",
            },
            {
                "kind": "json",
                "label": "本次处理报告",
                "filename": "diffanon_report.json",
                "url": f"/files/{job_id}/report.json",
            },
        ],
    }


@app.get("/files/{job_id}/{filename}", name="get_result")
def get_result(job_id: str, filename: str) -> FileResponse:
    if not _job_pattern.fullmatch(job_id) or filename not in _result_files:
        raise HTTPException(404, "结果文件不存在。")
    job_dir = (OUTPUT_ROOT / job_id).resolve()
    if job_dir.parent != OUTPUT_ROOT.resolve():
        raise HTTPException(404, "结果文件不存在。")
    path = job_dir / filename
    if not path.is_file():
        raise HTTPException(404, "结果文件不存在或已经过期。")
    media_type, download_name = _result_files[filename]
    return FileResponse(path, media_type=media_type, filename=download_name)
