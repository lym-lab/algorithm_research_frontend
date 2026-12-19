"""老师前端适配 FastAPI HTTP 后端服务 (分工 B) — 直连 A 的真实引擎

启动方式（在仓库根目录）：
    uvicorn backend.service.api:app --host 127.0.0.1 --port 8000 --reload
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .audio_io import read_stereo_wav, write_stereo_wav
from .boundary_smoothing import DEMO_SMOOTHING_MS, smooth_embedding_boundaries
from .engine_adapter import (
    ServiceError,
    embed_audio,
    extract_audio,
    make_config,
    make_reframe_context,
)
from .metrics import compute_snr_db
from .waveform import save_waveform_compare_png

MAX_UPLOAD_BYTES = 30 * 1024 * 1024  # 30 MB
TASK_TTL_SECONDS = int(os.getenv("TASK_TTL_SECONDS", "3600"))
STORAGE_ROOT = Path(os.getenv("WATERMARK_STORAGE_DIR", "./runtime_files")).resolve()
STORAGE_ROOT.mkdir(parents=True, exist_ok=True)

ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("CORS_ALLOW_ORIGINS", "*").split(",") if o.strip()
]

app = FastAPI(title="LCBC Audio Watermark API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _cleanup_expired_tasks() -> None:
    now = time.time()
    for child in STORAGE_ROOT.iterdir():
        if not child.is_dir():
            continue
        try:
            if now - child.stat().st_mtime > TASK_TTL_SECONDS:
                shutil.rmtree(child, ignore_errors=True)
        except OSError:
            pass


def _error_response(status_code: int, message: str, error_code: str = "INVALID_ARGUMENT") -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message, "error_code": error_code})


def _safe_filename(name: str | None, fallback: str = "input.wav") -> str:
    if not name:
        return fallback
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)
    return cleaned or fallback


def _build_file_url(request: Request, task_id: str, filename: str) -> str:
    public_base = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")
    if public_base:
        return f"{public_base}/files/{task_id}/{filename}"
    return f"{str(request.base_url).rstrip('/')}/files/{task_id}/{filename}"


def _parse_parameters(raw_params: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw_params) if raw_params.strip() else {}
    except json.JSONDecodeError as exc:
        raise ServiceError("INVALID_ARGUMENT", f"parameters 不是合法 JSON: {exc}", 400) from exc
    if not isinstance(parsed, dict):
        raise ServiceError("INVALID_ARGUMENT", "parameters 必须是 JSON 对象", 400)
    return parsed


def _map_engine_error_status(error_code: str | None) -> int:
    if error_code == "INVALID_ARGUMENT":
        return 400
    if error_code in ("INSUFFICIENT_CAPACITY", "EMBEDDING_FAILED", "WATERMARK_BUILD_FAILED", "EXTRACTION_FAILED", "DECODE_FAILED"):
        return 422
    return 500


@app.get("/health")
def health_check() -> dict[str, Any]:
    return {"status": "ok", "engine_mode": "real", "backend": "backend/watermark/engine.py"}


@app.post("/process")
async def process_audio(
    request: Request,
    input_audio: UploadFile = File(...),
    method_id: str = Form(...),
    parameters: str = Form("{}"),
) -> JSONResponse:
    _cleanup_expired_tasks()
    task_id = uuid.uuid4().hex
    task_dir = STORAGE_ROOT / task_id
    task_dir.mkdir(parents=True, exist_ok=True)

    try:
        raw_bytes = await input_audio.read()
        if len(raw_bytes) == 0:
            raise ServiceError("UNSUPPORTED_AUDIO", "上传的音频文件为空", 415)
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise ServiceError("INVALID_ARGUMENT", "上传文件超过 30 MB 限制", 400)

        in_name = _safe_filename(input_audio.filename, "input.wav")
        if not in_name.lower().endswith(".wav"):
            in_name += ".wav"
        in_path = task_dir / f"src_{in_name}"
        in_path.write_bytes(raw_bytes)

        params = _parse_parameters(parameters)
        operation = str(params.get("operation", "embed")).strip().lower()
        if operation not in ("embed", "extract"):
            raise ServiceError("INVALID_ARGUMENT", f"operation 仅支持 embed 或 extract，当前为 {operation}", 400)

        try:
            embed_rate_bps = int(params.get("embed_rate_bps", 10))
            pn_seed = int(params.get("pn_seed", 42))
            t1 = float(params.get("t1", 0.80))
            orig_sc_raw = params.get("original_sample_count")
            length_scale_raw = params.get("length_scale")
            original_sample_count = int(orig_sc_raw) if orig_sc_raw not in (None, "", "null") else None
            length_scale = float(length_scale_raw) if length_scale_raw not in (None, "", "null") else None
        except (TypeError, ValueError) as exc:
            raise ServiceError("INVALID_ARGUMENT", f"参数类型转换失败: {exc}", 400) from exc

        cfg = make_config(embed_rate_bps=embed_rate_bps, t1=t1, pn_seed=pn_seed)
        audio, sr = read_stereo_wav(in_path)
        t_start = time.perf_counter()

        if operation == "embed":
            smoothing = params.get("boundary_smoothing", False)
            if not isinstance(smoothing, bool):
                raise ServiceError("INVALID_ARGUMENT", "boundary_smoothing 必须是布尔值", 400)
            payload_hex = str(params.get("payload_hex", "A1B2C3D4")).strip().upper()
            res = embed_audio(audio, sr, payload_hex, cfg)
            if not res.ok or res.audio is None:
                raise ServiceError(
                    res.error_code or "EMBEDDING_FAILED",
                    res.message,
                    _map_engine_error_status(res.error_code),
                )

            out_wav_name = "marked.wav"
            out_wav_path = task_dir / out_wav_name
            marked = res.audio
            if smoothing:
                frame_length = res.metadata["frame_length"]
                boundaries = range(frame_length, res.metadata["embedded_bits"] * frame_length + 1, frame_length)
                marked = smooth_embedding_boundaries(audio, marked, boundaries, sr)
            write_stats = write_stereo_wav(out_wav_path, marked, sr, allow_clip=not smoothing)
            reloaded, _ = read_stereo_wav(out_wav_path)
            snr_db = compute_snr_db(audio, reloaded)
            elapsed = round(time.perf_counter() - t_start, 4)

            meta_summary = {k: v for k, v in res.metadata.items() if k != "per_frame_diagnostics"}
            report = {
                "operation": "embed",
                "method_id": method_id,
                "task_id": task_id,
                "payload_hex": payload_hex,
                "boundary_smoothing_ms": DEMO_SMOOTHING_MS if smoothing else 0,
                "original_sample_count": int(audio.shape[0]),
                "snr_db": None if snr_db is None else round(snr_db, 3),
                "elapsed_s": elapsed,
                "write_stats": write_stats,
                "engine_summary": meta_summary,
            }
            waveform_name = "waveform_compare.png"
            save_waveform_compare_png(audio, reloaded, sr, task_dir / waveform_name)
            report_name = "report.json"
            (task_dir / report_name).write_text(
                json.dumps(report, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )

            return JSONResponse(
                status_code=200,
                content={
                    "message": f"水印嵌入完成（版权ID: {payload_hex}，原始每声道采样点数: {audio.shape[0]}）",
                    "artifacts": [
                        {
                            "kind": "audio",
                            "label": "带水印音频",
                            "filename": out_wav_name,
                            "url": _build_file_url(request, task_id, out_wav_name),
                        },
                        {
                            "kind": "image",
                            "label": "Original vs. Watermarked Waveform",
                            "filename": waveform_name,
                            "url": _build_file_url(request, task_id, waveform_name),
                        },
                        {
                            "kind": "json",
                            "label": "嵌入处理报告",
                            "filename": report_name,
                            "url": _build_file_url(request, task_id, report_name),
                        },
                    ],
                },
            )

        # operation == "extract"
        reframe_ctx = make_reframe_context(
            original_sample_count=original_sample_count,
            length_scale=length_scale,
        )
        res = extract_audio(audio, sr, cfg, reframe=reframe_ctx)
        elapsed = round(time.perf_counter() - t_start, 4)

        # NO_VALID_SYNC / PAYLOAD_CONFLICT 属于提取正常完成但未同步/冲突，返回 200 + 报告
        if not res.ok and res.error_code not in ("NO_VALID_SYNC", "PAYLOAD_CONFLICT"):
            raise ServiceError(
                res.error_code or "EXTRACTION_FAILED",
                res.message,
                _map_engine_error_status(res.error_code),
            )

        meta_summary = {
            k: v
            for k, v in res.metadata.items()
            if k not in ("frame_boundaries", "frame_lengths", "coefficient_counts")
        }
        report = {
            "operation": "extract",
            "method_id": method_id,
            "task_id": task_id,
            "ok": res.ok,
            "sync_ok": res.ok,
            "error_code": res.error_code,
            "message": res.message,
            "extracted_payload_hex": res.payload_hex,
            "elapsed_s": elapsed,
            "engine_summary": meta_summary,
        }
        report_name = "extract_report.json"
        (task_dir / report_name).write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

        msg = (
            f"水印提取成功，版权 ID: {res.payload_hex}"
            if res.ok
            else f"提取完成但未恢复一致版权 ID（{res.error_code}: {res.message}）"
        )
        return JSONResponse(
            status_code=200,
            content={
                "message": msg,
                "artifacts": [
                    {
                        "kind": "json",
                        "label": "提取结果报告",
                        "filename": report_name,
                        "url": _build_file_url(request, task_id, report_name),
                    }
                ],
            },
        )

    except ServiceError as exc:
        shutil.rmtree(task_dir, ignore_errors=True)
        return _error_response(exc.http_status, exc.message, exc.error_code)
    except Exception:
        shutil.rmtree(task_dir, ignore_errors=True)
        return _error_response(500, "服务器内部处理异常，请检查音频格式或联系管理员", "INTERNAL_ERROR")


@app.get("/files/{task_id}/{filename}")
def download_artifact(task_id: str, filename: str) -> FileResponse:
    if not re.fullmatch(r"[a-f0-9]{32}", task_id):
        return _error_response(400, "非法的 task_id", "INVALID_ARGUMENT")  # type: ignore
    safe_name = _safe_filename(filename, "")
    target = (STORAGE_ROOT / task_id / safe_name).resolve()
    if not str(target).startswith(str(STORAGE_ROOT)) or not target.is_file():
        return _error_response(404, "请求的文件不存在或已过期清理", "NOT_FOUND")  # type: ignore
    media_type = {".wav": "audio/wav", ".png": "image/png"}.get(target.suffix, "application/json")
    return FileResponse(path=str(target), filename=safe_name, media_type=media_type)
