from __future__ import annotations

import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import base64
import json
import logging
import shutil
import time
import uuid
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .backend import InferenceEngine, N019Backend, sha256_file
from .config import ServiceConfig


LOGGER = logging.getLogger("n019_service")
UPLOAD_CHUNK_BYTES = 1024 * 1024
ALLOWED_AUDIO_SUFFIXES = frozenset({".wav", ".flac"})
ALLOWED_CONTENT_TYPES = frozenset(
    {
        "application/octet-stream",
        "audio/flac",
        "audio/wav",
        "audio/wave",
        "audio/x-flac",
        "audio/x-wav",
    }
)
DOWNLOAD_FILENAMES = frozenset({"anonymized.wav", "report.json"})


def create_app(
    *,
    engine: InferenceEngine | None = None,
    config: ServiceConfig | None = None,
) -> FastAPI:
    service_config = config or ServiceConfig.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        service_config.results_dir.mkdir(parents=True, exist_ok=True)
        loaded_engine = engine or N019Backend(service_config)
        application.state.engine = loaded_engine
        application.state.process_lock = asyncio.Lock()
        application.state.worker = ThreadPoolExecutor(max_workers=1)
        cleanup_task = asyncio.create_task(
            _cleanup_expired_jobs(
                service_config.results_dir,
                service_config.result_ttl_seconds,
            )
        )
        try:
            yield
        finally:
            cleanup_task.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup_task
            application.state.worker.shutdown(wait=True)
            loaded_engine.close()

    application = FastAPI(
        title="N019 DU-orig-nt anonymisation service",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition"],
    )

    @application.exception_handler(HTTPException)
    async def http_error(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": str(exc.detail)},
            headers=exc.headers,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        LOGGER.warning("Request validation failed: %s", exc.errors())
        return JSONResponse(
            status_code=422,
            content={"error": "请求字段格式不正确"},
        )

    @application.exception_handler(Exception)
    async def unexpected_error(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        LOGGER.exception("Unhandled service error", exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={"error": "语音匿名化服务发生内部错误"},
        )

    @application.get("/api" if os.getenv("N019_STATIC_DIR") else "/")
    async def root() -> dict[str, str]:
        return {
            "service": "n019",
            "health": "/health",
            "process": "/process",
        }

    @application.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        current_engine: InferenceEngine = request.app.state.engine
        model = current_engine.metadata().copy()
        model.setdefault("scenarios", [service_config.scenario])
        return {
            "status": "ok",
            "ready": True,
            "method_id": service_config.method_id,
            "scenario": service_config.scenario,
            "limits": {
                "max_upload_bytes": service_config.max_upload_bytes,
                "min_duration_seconds": service_config.min_duration_seconds,
                "max_duration_seconds": service_config.max_duration_seconds,
            },
            "model": model,
        }

    @application.post("/process")
    async def process(
        request: Request,
        input_file: UploadFile = File(...),
        method_id: str = Form(...),
        parameters: str = Form(...),
    ) -> dict[str, Any]:
        if method_id != service_config.method_id:
            raise HTTPException(
                status_code=422,
                detail=f"不支持的方法 ID: {method_id}",
            )
        current_engine: InferenceEngine = request.app.state.engine
        model = current_engine.metadata()
        seed, scenario, candidates = _parse_parameters(parameters, service_config)
        if scenario not in model.get("scenarios", [service_config.scenario]):
            raise HTTPException(status_code=422, detail="当前模型不支持该场景")
        _, duration_mode, voice = scenario.split("-")
        if candidates>1 and (duration_mode not in ("nt","ecapa") or candidates not in model.get("duration_candidates",[])):
            raise HTTPException(status_code=422, detail="候选筛选仅用于 NT 或 ECAPA 条件时长")

        original_name = Path(input_file.filename or "input.wav").name
        suffix = Path(original_name).suffix.lower()
        if suffix not in ALLOWED_AUDIO_SUFFIXES:
            raise HTTPException(
                status_code=422,
                detail="仅支持 WAV 或 FLAC 单文件",
            )
        if input_file.content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=422,
                detail=f"不支持的音频 Content-Type: {input_file.content_type}",
            )

        job_id = uuid.uuid4().hex
        job_dir = service_config.results_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=False)
        input_path = job_dir / f"input{suffix}"
        output_path = job_dir / "anonymized.wav"
        report_path = job_dir / "report.json"
        started = time.perf_counter()
        try:
            await _write_upload_limited(
                input_file,
                input_path,
                max_bytes=service_config.max_upload_bytes,
            )
            if not input_path.is_file() or input_path.stat().st_size == 0:
                raise HTTPException(
                    status_code=422,
                    detail="上传的音频文件为空",
                )
            input_duration = _validate_audio(
                input_path,
                min_seconds=service_config.min_duration_seconds,
                max_seconds=service_config.max_duration_seconds,
            )
            input_sha256 = await asyncio.to_thread(sha256_file, input_path)
            lock: asyncio.Lock = request.app.state.process_lock
            async with lock:
                result = await asyncio.get_running_loop().run_in_executor(
                    request.app.state.worker, partial(current_engine.process,
                    input_path=input_path,
                    output_path=output_path,
                    method_id=method_id,
                    seed=seed,
                    scenario=scenario,
                    **({"candidates":candidates} if candidates>1 else {}),
                    input_sha256=input_sha256,
                ))
            if not output_path.is_file() or output_path.stat().st_size == 0:
                raise RuntimeError("Inference did not create an output WAV")
            output_duration = _validate_output_audio(
                output_path,
                max_seconds=max(
                    service_config.max_duration_seconds * (1 if duration_mode == "orig" else 3),
                    input_duration + 2.0,
                ),
            )
            output_sha256 = await asyncio.to_thread(sha256_file, output_path)
            runtime_seconds = time.perf_counter() - started
            version = f"{voice}_vocoder.pt"
            report = {
                "method_id": service_config.method_id,
                "scenario": scenario,
                "seed": seed,
                "candidates": candidates,
                "selection": getattr(result,"selection",None),
                "vocoder_variant": voice,
                "input": {
                    "filename": original_name,
                    "sample_rate_hz": 16_000,
                    "duration_seconds": input_duration,
                    "sha256": input_sha256,
                },
                "output": {
                    "filename": "anonymized.wav",
                    "sample_rate_hz": 16_000,
                    "duration_seconds": output_duration,
                    "sha256": output_sha256,
                },
                "target_speaker": result.target_speaker,
                "model_version": version,
                "runtime_seconds": runtime_seconds,
                "inference": {
                    "hubert_layer": 6,
                    "hubert_frames": result.hubert_frames,
                    "collapsed_units": result.collapsed_units,
                    "duration_mode": duration_mode,
                    "voice_mode": voice,
                    "device": result.device,
                    "candidate_reranking": candidates > 1,
                    "residual_embedding": False,
                },
                "model_assets_sha256": model["assets_sha256"],
            }
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            input_path.unlink(missing_ok=True)
        except HTTPException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            LOGGER.exception("Job %s failed", job_id, exc_info=exc)
            raise

        audio_url = _artifact_url(
            request,
            service_config,
            job_id,
            "anonymized.wav",
        )
        report_url = _artifact_url(
            request,
            service_config,
            job_id,
            "report.json",
        )
        preview = {}
        if request.query_params.get("preview") == "1":
            preview["preview"] = {
                "wav": base64.b64encode(output_path.read_bytes()).decode("ascii"),
                "report": report,
            }
        return {
            **preview,
            "message": "语音匿名化完成",
            "artifacts": [
                {
                    "kind": "audio",
                    "label": "匿名化语音",
                    "filename": "anonymized.wav",
                    "url": audio_url,
                },
                {
                    "kind": "json",
                    "label": "处理报告",
                    "filename": "report.json",
                    "url": report_url,
                },
            ],
        }

    @application.get(
        "/files/{job_id}/{filename}",
        name="download_file",
    )
    async def download_file(job_id: str, filename: str) -> FileResponse:
        if not _valid_job_id(job_id) or filename not in DOWNLOAD_FILENAMES:
            raise HTTPException(status_code=404, detail="结果文件不存在")
        path = service_config.results_dir / job_id / filename
        if not path.is_file():
            raise HTTPException(status_code=404, detail="结果文件不存在")
        media_type = (
            "audio/wav" if filename.endswith(".wav") else "application/json"
        )
        return FileResponse(
            path,
            media_type=media_type,
            filename=filename,
        )

    if os.getenv("COURSE_CMW") == "1":
        from service import app as cmw

        application.mount("/cmw", cmw)
        inference = asyncio.Lock()

        @application.middleware("http")
        async def limit_inference(request: Request, call_next):
            if request.method == "POST":
                length = request.headers.get("content-length", "")
                if not length.isdigit() or int(length) > 25 * 1024 * 1024:
                    return JSONResponse({"error": "请求体缺少长度或超过 25 MiB"}, status_code=413)
                if inference.locked():
                    return JSONResponse({"error": "服务器正在处理另一份文件，请稍后重试"}, status_code=429)
                async with inference:
                    return await call_next(request)
            return await call_next(request)

    if os.getenv("COURSE_DOWNLOAD_DIR"):
        from fastapi.staticfiles import StaticFiles
        application.mount("/downloads", StaticFiles(directory=os.environ["COURSE_DOWNLOAD_DIR"]))

    static = os.getenv("N019_STATIC_DIR")
    if static:
        from fastapi.staticfiles import StaticFiles
        application.mount("/",StaticFiles(directory=static,html=True),name="studio")
    return application


def _parse_parameters(raw: str, config: ServiceConfig) -> tuple[int, str, int]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=422,
            detail="parameters 必须是 JSON 字符串",
        ) from exc
    if not isinstance(value, dict):
        raise HTTPException(
            status_code=422,
            detail="parameters 必须是 JSON 对象",
        )
    unknown = sorted(set(value) - {"seed", "scenario", "candidates"})
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"不支持参数: {', '.join(unknown)}",
        )
    seed = value.get("seed", config.target_seed)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise HTTPException(status_code=422, detail="seed 必须是整数")
    if not 0 <= seed <= 2_147_483_647:
        raise HTTPException(
            status_code=422,
            detail="seed 必须在 0 到 2147483647 之间",
        )
    scenario = value.get("scenario", config.scenario)
    if not isinstance(scenario, str):
        raise HTTPException(status_code=422, detail="scenario 必须是字符串")
    count = value.get("candidates",1)
    if type(count) is not int or count not in (1,2,4):
        raise HTTPException(status_code=422,detail="候选数需为 1、2 或 4")
    return seed, scenario, count


async def _write_upload_limited(
    upload: UploadFile,
    destination: Path,
    *,
    max_bytes: int,
) -> None:
    total = 0
    with destination.open("wb") as handle:
        while True:
            block = await upload.read(UPLOAD_CHUNK_BYTES)
            if not block:
                break
            total += len(block)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"上传文件超过 {max_bytes} 字节限制",
                )
            handle.write(block)
    await upload.close()


def _validate_audio(
    path: Path,
    *,
    min_seconds: float,
    max_seconds: float,
) -> float:
    from n019.audio import SAMPLE_RATE, load_audio_16k

    try:
        waveform = load_audio_16k(path)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail="无法解码上传文件，请使用有效的 WAV 或 FLAC 音频",
        ) from exc
    duration = float(waveform.numel() / SAMPLE_RATE)
    if duration < min_seconds or duration > max_seconds:
        raise HTTPException(
            status_code=422,
            detail=(
                f"音频时长必须为 {min_seconds:g} 到 "
                f"{max_seconds:g} 秒，当前为 {duration:.3f} 秒"
            ),
        )
    return duration


def _validate_output_audio(path: Path, *, max_seconds: float) -> float:
    from n019.audio import SAMPLE_RATE, load_audio_16k

    try:
        waveform = load_audio_16k(path)
    except Exception as exc:
        raise RuntimeError("Generated output is not a valid audio file") from exc
    duration = float(waveform.numel() / SAMPLE_RATE)
    if duration <= 0.0 or duration > max_seconds:
        raise RuntimeError(
            f"Generated output duration is invalid: {duration:.3f} seconds"
        )
    return duration


def _artifact_url(
    request: Request,
    config: ServiceConfig,
    job_id: str,
    filename: str,
) -> str:
    relative = f"/files/{job_id}/{filename}"
    if config.public_base_url:
        return f"{config.public_base_url}{relative}"
    return str(request.url_for("download_file", job_id=job_id, filename=filename))


def _valid_job_id(value: str) -> bool:
    return len(value) == 32 and all(char in "0123456789abcdef" for char in value)


async def _cleanup_expired_jobs(results_dir: Path, ttl_seconds: int) -> None:
    interval = min(max(ttl_seconds // 4, 60), 3600)
    while True:
        await asyncio.sleep(interval)
        cutoff = time.time() - ttl_seconds
        try:
            entries = await asyncio.to_thread(lambda: list(results_dir.iterdir()))
        except FileNotFoundError:
            continue
        for entry in entries:
            if not entry.is_dir() or not _valid_job_id(entry.name):
                continue
            try:
                newest = max(
                    path.stat().st_mtime
                    for path in entry.iterdir()
                )
            except (FileNotFoundError, ValueError):
                continue
            if newest < cutoff:
                shutil.rmtree(entry, ignore_errors=True)


app = create_app()
