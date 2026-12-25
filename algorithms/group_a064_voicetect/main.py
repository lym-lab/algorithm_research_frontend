"""VoiceTect 算法服务（FastAPI）。

契约（对应 docs/算法接入规范.md）：
  * POST 接收 multipart/form-data：素材文件字段 + method_id + parameters(JSON 字符串)
  * 同一请求内同步等待结果，处理完成后返回 200 + {"message": str, "artifacts": [...]}
  * 失败返回非 2xx + {"error": "用户可理解的说明"}
  * 结果 URL 必须是浏览器可访问的 HTTP(S) 地址（不能是服务器磁盘路径）
  * 需要允许前端来源跨域

启动：
  uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

import core

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("voicetect")

# ------------------------------------------------------------------ 配置

SERVICE_NAME = "voicetect"
SERVICE_VERSION = "1.0.0"

RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "/opt/voicetect/results")).resolve()
INCOMING_DIR = RESULTS_DIR / "_incoming"
RESULT_TTL_HOURS = float(os.getenv("RESULT_TTL_HOURS", "24"))
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "20"))
MAX_AUDIO_SEC = float(os.getenv("MAX_AUDIO_SEC", "30"))
MAX_ITERS = int(os.getenv("MAX_ITERS", "300"))
QUEUE_TIMEOUT_SEC = float(os.getenv("QUEUE_TIMEOUT_SEC", "600"))
DEVICE = os.getenv("DEVICE", "").strip() or None

# 结果 URL 的前缀。两种用法二选一：
#   PUBLIC_BASE_URL=http://119.3.178.132/api      -> 拼接为 .../files/<task>/x.wav
#   留空则由请求头推导（X-Forwarded-Proto/Host + PUBLIC_PATH_PREFIX）
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").strip()
PUBLIC_PATH_PREFIX = os.getenv("PUBLIC_PATH_PREFIX", "").strip()

ALLOW_ORIGINS = [o.strip() for o in os.getenv("ALLOW_ORIGINS", "*").split(",") if o.strip()]

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
INCOMING_DIR.mkdir(parents=True, exist_ok=True)

# 单卡串行：T4 上一次只跑一条，避免并发争显存
_sem = asyncio.Semaphore(1)
_engine: core.VoiceTectEngine | None = None
_started_at = time.time()


# ------------------------------------------------------------------ 工具

def purge_expired(ttl_hours: float = RESULT_TTL_HOURS) -> int:
    """删除超过保留期的结果目录，返回删除数量。"""
    deadline = time.time() - ttl_hours * 3600
    removed = 0
    for item in RESULTS_DIR.iterdir():
        if not item.is_dir() or item.name == INCOMING_DIR.name:
            continue
        try:
            if item.stat().st_mtime < deadline:
                shutil.rmtree(item, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    for item in INCOMING_DIR.glob("*"):
        try:
            if item.stat().st_mtime < deadline:
                item.unlink(missing_ok=True)
        except OSError:
            continue
    return removed


async def _cleanup_loop():
    while True:
        await asyncio.sleep(1800)
        try:
            n = await run_in_threadpool(purge_expired)
            if n:
                logger.info("清理过期结果目录 %d 个（保留 %sh）", n, RESULT_TTL_HOURS)
        except Exception:  # noqa: BLE001 - 清理失败不能影响服务
            logger.exception("清理任务异常")


def artifact_url(request: Request, rel_path: str) -> str:
    """构造浏览器可访问的结果地址。"""
    rel_path = rel_path.lstrip("/")
    if PUBLIC_BASE_URL:
        return f"{PUBLIC_BASE_URL.rstrip('/')}/files/{rel_path}"
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = (request.headers.get("x-forwarded-host")
            or request.headers.get("host") or request.url.netloc)
    prefix = PUBLIC_PATH_PREFIX.rstrip("/")
    return f"{proto}://{host}{prefix}/files/{rel_path}"


def parse_parameters(raw: str) -> dict:
    raw = (raw or "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"parameters 不是合法 JSON：{exc.msg}") from exc
    if not isinstance(data, dict):
        raise HTTPException(400, "parameters 必须是 JSON 对象")
    return data


def pick_number(params: dict, key: str, default: float, low: float, high: float) -> float | None:
    value = params.get(key)
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f"参数 {key} 必须是数字") from exc
    if not (low <= num <= high):
        raise HTTPException(400, f"参数 {key} 超出范围：应在 {low} - {high} 之间")
    return num


# ------------------------------------------------------------------ 生命周期

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    logger.info("加载 VoiceTect 引擎（device=%s）", DEVICE or "auto")
    _engine = core.VoiceTectEngine(core.VoiceTectConfig(), device=DEVICE)
    info = _engine.info()
    logger.info("引擎就绪：%s / %s / torch %s (CUDA %s)",
                info["device"], info["device_name"], info["torch"], info["cuda_build"])

    # 把 cuDNN 固定形状调优成本从首个请求里摘出去
    warm = await run_in_threadpool(_engine.warmup)
    logger.info("预热完成：%.1f s（cuDNN 固定形状调优，只付一次）", warm)

    purged = await run_in_threadpool(purge_expired)
    if purged:
        logger.info("启动时清理历史结果 %d 个", purged)

    cleaner = asyncio.create_task(_cleanup_loop())
    try:
        yield
    finally:
        cleaner.cancel()


app = FastAPI(
    title="VoiceTect 算法服务",
    version=SERVICE_VERSION,
    description="韵律扰动式语音防护（VoiceTect 复现）：输入一段语音，返回保护后语音与客观指标报告。",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOW_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"],
)

app.mount("/files", StaticFiles(directory=str(RESULTS_DIR)), name="files")


# ------------------------------------------------------------ 统一错误出口

@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    fields = "、".join(".".join(str(p) for p in err.get("loc", [])[1:]) for err in exc.errors()[:3])
    return JSONResponse({"error": f"请求字段不完整或格式不正确：{fields}"}, status_code=400)


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    logger.exception("未捕获异常：%s %s", request.method, request.url.path)
    return JSONResponse({"error": "算力服务内部错误，请稍后重试；若持续失败请联系维护者查看服务日志。"},
                        status_code=500)


# ------------------------------------------------------------------ 路由

@app.get("/")
async def root():
    return {
        "service": SERVICE_NAME,
        "version": SERVICE_VERSION,
        "endpoint": "POST /process (multipart/form-data)",
        "retention_hours": RESULT_TTL_HOURS,
        "limits": {"max_upload_mb": MAX_UPLOAD_MB, "max_audio_sec": MAX_AUDIO_SEC, "max_iters": MAX_ITERS},
    }


@app.get("/health")
async def health():
    if _engine is None:
        raise HTTPException(503, "引擎尚未就绪")
    return {
        "status": "ok",
        "uptime_sec": round(time.time() - _started_at, 1),
        "busy": _sem.locked(),
        "retention_hours": RESULT_TTL_HOURS,
        **_engine.info(),
    }


@app.post("/process")
async def process(
    request: Request,
    method_id: str | None = Form(default=None),
    parameters: str = Form(default="{}"),
    input_audio: UploadFile | None = File(default=None),
    audio: UploadFile | None = File(default=None),
    file: UploadFile | None = File(default=None),
):
    if _engine is None:
        raise HTTPException(503, "引擎尚未就绪，请稍后重试")

    upload = input_audio or audio or file
    if upload is None:
        raise HTTPException(400, "缺少音频文件字段：请用 input_audio 上传语音素材")

    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in core.SUPPORTED_SUFFIXES:
        raise HTTPException(415, "仅支持 WAV / FLAC / OGG / MP3 音频，请转换后重试")

    data = await upload.read()
    if not data:
        raise HTTPException(400, "上传的音频文件为空")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"文件超过 {MAX_UPLOAD_MB:.0f} MB 限制")

    params = parse_parameters(parameters)
    epsilon_255 = pick_number(params, "epsilon_255", 8.0, 1.0, 16.0)
    iters = pick_number(params, "iters", 100.0, 1.0, float(MAX_ITERS))
    lambda_stft = pick_number(params, "lambda_stft", 0.2, 0.0, 2.0)

    task_id = uuid.uuid4().hex[:16]
    task_dir = RESULTS_DIR / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    src_path = INCOMING_DIR / f"{task_id}{suffix}"
    src_path.write_bytes(data)

    logger.info("任务 %s 开始：method=%s iters=%s eps255=%s size=%.1fMB",
                task_id, method_id or "-", iters or "默认", epsilon_255 or "默认", len(data) / 1024 / 1024)

    ok = False
    try:
        try:
            await asyncio.wait_for(_sem.acquire(), timeout=QUEUE_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            raise HTTPException(503, "算力队列已满（GPU 单卡正在处理其他任务），请稍后重试")

        try:
            payload = await run_in_threadpool(
                _engine.process,
                src_path,
                task_dir,
                epsilon=(epsilon_255 / 255.0) if epsilon_255 is not None else None,
                num_iter=int(iters) if iters is not None else None,
                lambda_stft=lambda_stft,
                max_seconds=MAX_AUDIO_SEC,
            )
            ok = True
        except ValueError as exc:            # 音频层面的可预期错误 -> 400
            raise HTTPException(400, str(exc)) from exc
        finally:
            _sem.release()
    finally:
        src_path.unlink(missing_ok=True)
        if not ok:
            shutil.rmtree(task_dir, ignore_errors=True)

    metrics = payload["metrics"]
    message = (
        f"VoiceTect 处理完成：音高置信度 {metrics['conf_before']:.3f} → {metrics['conf_after']:.3f}，"
        f"有话帧占比 {metrics['voiced_before'] * 100:.1f}% → {metrics['voiced_after'] * 100:.1f}%，"
        f"扰动 SNR {metrics['snr_db']:.1f} dB，用时 {payload['runtime']['process_sec']:.1f} s。"
        f"结果保留 {RESULT_TTL_HOURS:.0f} 小时后自动清理。"
    )
    logger.info("任务 %s 完成：%.1fs  SNR %.1f dB  conf %.3f→%.3f", task_id,
                payload["runtime"]["process_sec"], metrics["snr_db"],
                metrics["conf_before"], metrics["conf_after"])

    stem = Path(upload.filename or "audio").stem or "audio"
    return {
        "message": message,
        "artifacts": [
            {
                "kind": "audio",
                "label": "保护后语音（16 kHz WAV）",
                "filename": f"{stem}_protected.wav",
                "url": artifact_url(request, f"{task_id}/protected.wav"),
            },
            {
                "kind": "json",
                "label": "客观指标报告",
                "filename": "report.json",
                "url": artifact_url(request, f"{task_id}/report.json"),
            },
        ],
        "metrics": metrics,
        "task_id": task_id,
        "retention_hours": RESULT_TTL_HOURS,
    }
