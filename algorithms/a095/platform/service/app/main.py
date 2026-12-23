import asyncio
import json
import logging
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config, inference, media
from .jobs import JobStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("a095.service")

ALLOWED_PARAMETER_NAMES = {
    "projection_preset",
    "diffusion_steps",
    "intelligibility_cfg_rate",
    "similarity_cfg_rate",
}

config.ensure_dirs()
store = JobStore()


class ParameterError(ValueError):
    pass


def parse_parameters(raw: str) -> dict:
    try:
        payload = json.loads(raw or "{}")
    except json.JSONDecodeError as exc:
        raise ParameterError("parameters 必须是合法 JSON 字符串。") from exc
    if not isinstance(payload, dict):
        raise ParameterError("parameters 必须是 JSON 对象。")
    unknown = set(payload) - ALLOWED_PARAMETER_NAMES
    if unknown:
        raise ParameterError(f"不支持的参数：{', '.join(sorted(unknown))}。")

    preset = payload.get("projection_preset", "smooth21")
    if preset not in inference.VALID_PRESETS:
        raise ParameterError(f"projection_preset 必须是 {', '.join(inference.VALID_PRESETS)} 之一。")

    steps = payload.get("diffusion_steps", 30)
    if isinstance(steps, bool) or not isinstance(steps, (int, float)) or int(steps) != steps:
        raise ParameterError("diffusion_steps 必须是整数。")
    steps = int(steps)
    if not 10 <= steps <= 50:
        raise ParameterError("diffusion_steps 范围是 10–50。")

    normalized = {"projection_preset": preset, "diffusion_steps": steps}
    for name, label in (
        ("intelligibility_cfg_rate", "可懂度 CFG 系数"),
        ("similarity_cfg_rate", "相似度 CFG 系数"),
    ):
        value = payload.get(name)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ParameterError(f"{label}必须是数字或留空。")
        value = float(value)
        if not 0 <= value <= 5:
            raise ParameterError(f"{label}范围是 0–5。")
        normalized[name] = value
    return normalized


def _artifact_url(job_id: str, filename: str) -> str:
    relative = f"files/{job_id}/{filename}"
    if config.PUBLIC_BASE_URL:
        return f"{config.PUBLIC_BASE_URL}/{relative}"
    return relative


PRESET_LABELS = {
    "smooth21": "Smooth-21",
    "smooth": "Smooth",
    "global": "Global",
    "token": "Token",
}


def _success_payload(job) -> dict:
    metrics = job.metrics or {}
    similarity = metrics.get("speaker_similarity", {})
    cosine = similarity.get("source_output")
    audio = metrics.get("audio", {}).get("output", {})
    timing = metrics.get("timing", {})
    preset = (job.parameters or {}).get("projection_preset", "smooth21")
    preset_label = PRESET_LABELS.get(preset, preset)
    message_parts = [f"A095 {preset_label} Projected CFG 真实 CPU 推理完成。"]
    if cosine is not None:
        message_parts.append(f"CAM++ 源-输出说话人相似度 {cosine:.4f}（同一说话人自比为 1.0）。")
    else:
        message_parts.append("CAM++ 说话人指标未生成，详见指标 JSON。")
    if audio:
        message_parts.append(f"输出时长 {audio.get('duration_sec', 0):.2f} 秒。")
    message_parts.append(
        f"推理 {timing.get('inference_seconds', 0):.1f} 秒，总耗时 {timing.get('total_seconds', 0):.1f} 秒。"
    )
    return {
        "message": "".join(message_parts),
        "artifacts": [
            {
                "kind": "audio",
                "label": "匿名化音频",
                "filename": "anonymized.wav",
                "url": _artifact_url(job.id, job.audio_result),
            },
            {
                "kind": "json",
                "label": "本次实验指标（CAM++、音频统计、参数与耗时）",
                "filename": "metrics.json",
                "url": _artifact_url(job.id, job.metrics_result),
            },
        ],
    }


async def _watch_disconnect(request: Request, job) -> None:
    try:
        while True:
            if await request.is_disconnected():
                logger.info("client disconnected, cancelling job %s", job.id)
                await store.cancel(job)
                return
            await asyncio.sleep(2)
    except asyncio.CancelledError:
        return


@asynccontextmanager
async def lifespan(app: FastAPI):
    problems = config.check_environment()
    if problems:
        for problem in problems:
            logger.error(problem)
        raise RuntimeError("A095 service environment is incomplete: " + "; ".join(problems))
    logger.info(
        "starting A095 service: repo=%s ar_ref=%s max_input=%.1fs queue=%d workers=%d",
        config.REPO_DIR,
        config.AR_REFERENCE,
        config.MAX_INPUT_SEC,
        config.MAX_QUEUE,
        config.WORKERS,
    )
    await store.start()
    try:
        yield
    finally:
        await store.stop()


def create_app() -> FastAPI:
    app = FastAPI(
        title="A095 Voice Anonymization Service",
        version="1.0.0",
        description="CPU FastAPI wrapper for the verified A095 Projected CFG pipeline (default Smooth-21).",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Content-Length", "Content-Type"],
    )
    app.mount("/files", StaticFiles(directory=config.RESULT_DIR), name="files")

    @app.get("/")
    async def index():
        return {
            "service": "A095 Voice Anonymization",
            "method_id": config.METHOD_ID,
            "process_endpoint": "/process",
            "health": "/healthz",
            "jobs": "/api/jobs/{job_id}",
            "limits": {
                "max_input_sec": config.MAX_INPUT_SEC,
                "max_upload_mb": config.MAX_UPLOAD_MB,
                "queue": config.MAX_QUEUE,
                "workers": config.WORKERS,
            },
        }

    @app.get("/healthz")
    async def healthz():
        problems = config.check_environment()
        queue = store.queue_state()
        status_code = 200 if not problems else 503
        return JSONResponse(
            status_code=status_code,
            content={"ok": not problems, "problems": problems, "queue": queue},
        )

    @app.get("/api/jobs/{job_id}")
    async def job_status(job_id: str):
        job = store.jobs.get(job_id)
        if job is None:
            return JSONResponse(status_code=404, content={"error": "任务不存在或已清理。"})
        return store.snapshot(job, include_log=True)

    @app.get("/api/jobs")
    async def job_list():
        jobs = sorted(store.jobs.values(), key=lambda item: item.created_at, reverse=True)[:20]
        return {"jobs": [store.snapshot(job) for job in jobs], "queue": store.queue_state()}

    @app.post("/process")
    async def process(
        request: Request,
        method_id: str = Form(...),
        parameters: str = Form("{}"),
        audio: UploadFile = File(...),
    ):
        if method_id != config.METHOD_ID:
            return JSONResponse(
                status_code=400,
                content={"error": f"method_id 不受支持，应为 {config.METHOD_ID}。"},
            )
        try:
            normalized = parse_parameters(parameters)
        except ParameterError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})

        filename = Path(audio.filename or "audio").name
        try:
            media.validate_upload_type(filename, audio.content_type)
        except media.AudioValidationError as exc:
            return JSONResponse(status_code=415, content={"error": str(exc)})

        temp_dir = config.TMP_DIR / uuid.uuid4().hex
        temp_dir.mkdir(parents=True, exist_ok=False)
        raw_path = temp_dir / "upload.bin"
        decoded_path = temp_dir / "input.wav"
        job = None
        try:
            await media.save_upload(audio, raw_path, config.MAX_UPLOAD_MB * 1024 * 1024)
            try:
                await asyncio.to_thread(media.decode_to_16k_mono, raw_path, decoded_path)
            except media.AudioValidationError as exc:
                return JSONResponse(status_code=422, content={"error": str(exc)})
            job = store.create_job(filename, normalized, decoded_path)
            if not store.submit(job):
                store.discard(job)
                return JSONResponse(
                    status_code=429,
                    content={"error": "当前排队已满（CPU 单任务顺序处理），请稍后重试。"},
                )
        except media.AudioValidationError as exc:
            return JSONResponse(status_code=413, content={"error": str(exc)})
        except Exception:
            logger.exception("failed to prepare upload")
            return JSONResponse(status_code=500, content={"error": "音频上传或解码失败，请重试。"})
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

        watcher = asyncio.create_task(_watch_disconnect(request, job))
        try:
            await asyncio.wait_for(job.done.wait(), timeout=config.REQUEST_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            await store.cancel(job)
            return JSONResponse(
                status_code=504,
                content={
                    "error": (
                        f"等待超时（{config.REQUEST_TIMEOUT_SEC} 秒）。CPU 推理较慢，"
                        "请缩短音频或稍后重试。"
                    )
                },
            )
        finally:
            watcher.cancel()

        if job.status == "succeeded":
            return _success_payload(job)
        if job.status == "cancelled":
            return JSONResponse(status_code=409, content={"error": job.error or "任务已取消。"})
        if job.status == "timed_out":
            return JSONResponse(status_code=504, content={"error": job.error or "推理超时。"})
        return JSONResponse(status_code=422, content={"error": job.error or "推理失败。"})

    return app


app = create_app()