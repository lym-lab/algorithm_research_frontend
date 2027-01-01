"""FastAPI server for the voice-protection demo platform."""
from __future__ import annotations

import json
import logging
import os
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from adapters.aware import AwareAdapter
from adapters.base import Adapter, AdapterBusy, AdapterError
from adapters.melshield import MODEL_PATH, MelShieldAdapter
from adapters.pop import PopAdapter

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
JOBS_DIR = Path(os.environ.get("APP_DATA_DIR", str(APP_DIR / "data" / "jobs"))).resolve()
MAX_BYTES = 20 * 1024 * 1024
ALLOWED_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
JOB_TTL_SECONDS = 24 * 3600
JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("app")

ADAPTERS: dict[str, Adapter] = {
    "melshield": MelShieldAdapter(),
    "pop": PopAdapter(),
    "aware": AwareAdapter(),
}
METHOD_ORDER = ["melshield", "pop", "aware"]
_last_cleanup = 0.0


def cleanup_jobs(force: bool = False) -> int:
    global _last_cleanup
    now = time.time()
    if not force and now - _last_cleanup < 3600:
        return 0
    _last_cleanup = now
    removed = 0
    if not JOBS_DIR.is_dir():
        return removed
    for child in JOBS_DIR.iterdir():
        try:
            if child.is_dir() and now - child.stat().st_mtime > JOB_TTL_SECONDS:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


@asynccontextmanager
async def lifespan(_: FastAPI):
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_jobs(force=True)
    log.info("jobs dir: %s", JOBS_DIR)
    log.info("device: %s | model: %s", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
             MODEL_PATH if MODEL_PATH.is_file() else "MISSING")
    yield


app = FastAPI(title="语音生成内容保护平台", version="0.1.0", lifespan=lifespan)
# 标准前端（algorithm_research_frontend）在 5173/4173 等端口以浏览器直接跨域调用本服务，
# 请求不带 Cookie（credentials: "omit"），因此开放跨域来源即可。
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

PROCESS_LABELS = {"melshield": "MelShield", "pop": "POP", "aware": "AWARE"}


def _adapter(method: str) -> Adapter:
    adapter = ADAPTERS.get(method)
    if adapter is None:
        raise HTTPException(status_code=404, detail=f"未知方法：{method}")
    return adapter


def _job_dir(job_id: str) -> Path:
    if not JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="任务号格式不正确")
    path = JOBS_DIR / job_id
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="任务不存在或已过期")
    return path


async def _save_upload(upload: UploadFile, target: Path) -> int:
    size = 0
    with target.open("wb") as fh:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_BYTES:
                fh.close()
                target.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="文件超过 20 MB 限制")
            fh.write(chunk)
    if size == 0:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="上传文件为空")
    return size


def _suffix(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail="仅支持 wav / mp3 / m4a / flac / ogg")
    return suffix


def _contract_error(status_code: int, message: str) -> JSONResponse:
    """标准前端契约错误格式：HTTP 非 2xx + {"error": "用户可理解的说明"}。"""
    return JSONResponse({"error": message}, status_code=status_code)


def _process_message(result: dict, method_key: str) -> str:
    label = PROCESS_LABELS.get(method_key, method_key)
    metrics = result.get("metrics") or {}
    parts: list[str] = []
    if method_key in {"melshield", "aware"}:
        expected = str(result.get("bits_expected") or "")
        errors = result.get("bit_errors")
        if errors is not None:
            parts.append(f"比特错误 {errors}/{len(expected)}")
        if result.get("confidence") is not None:
            parts.append(f"检测置信度 {result['confidence']}")
    else:
        value = next((item.get("value") for item in result.get("extra") or []
                      if item.get("label") == "代理重构损失" and item.get("value")), "")
        if value:
            parts.append(f"代理重构损失 {value}")
    if metrics.get("pesq") is not None:
        parts.append(f"PESQ {metrics['pesq']}")
    if metrics.get("stoi") is not None:
        parts.append(f"STOI {metrics['stoi']}")
    if result.get("elapsed_s") is not None:
        parts.append(f"耗时 {result['elapsed_s']} 秒")
    return f"{label} 处理完成：" + ("，".join(parts) or "结果已生成") + "。"


@app.get("/api/methods")
def list_methods():
    methods = []
    for key in METHOD_ORDER:
        adapter = ADAPTERS[key]
        item = adapter.info.to_dict()
        item["busy"] = adapter.busy()
        missing = adapter.missing_weights()
        item["weight_missing"] = missing
        item["model_present"] = not missing
        methods.append(item)
    return {
        "methods": methods,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "gpu": torch.cuda.is_available(),
    }


@app.get("/api/health")
def health():
    missing = {key: msg for key, msg in
               ((key, ADAPTERS[key].missing_weights()) for key in METHOD_ORDER) if msg}
    return {
        "status": "ok",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "busy": ADAPTERS["melshield"].busy(),
        "model_present": MODEL_PATH.is_file(),
        "missing_weights": missing,
        "jobs": len([p for p in JOBS_DIR.iterdir() if p.is_dir()]) if JOBS_DIR.is_dir() else 0,
    }


@app.post("/api/protect")
async def protect(
    file: UploadFile = File(...),
    method: str = Form(...),
    params: str = Form("{}"),
):
    adapter = _adapter(method)
    try:
        cfg = json.loads(params or "{}")
        if not isinstance(cfg, dict):
            raise ValueError
    except ValueError:
        raise HTTPException(status_code=400, detail="params 必须是 JSON 对象")

    suffix = _suffix(file.filename)
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    upload_path = job_dir / f"input{suffix}"
    await _save_upload(file, upload_path)
    cleanup_jobs()

    try:
        result = await run_in_threadpool(adapter.protect, upload_path, cfg, job_dir)
    except AdapterError as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc))
    except AdapterBusy as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:  # noqa: BLE001
        log.exception("protect failed")
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"处理失败：{exc}")

    result.update({
        "job_id": job_id,
        "method": method,
        "filename": file.filename,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "audio": {
            "original": f"/api/jobs/{job_id}/audio/original",
            "watermarked": f"/api/jobs/{job_id}/audio/watermarked",
        },
    })
    result.setdefault("simulated", False)
    (job_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return JSONResponse(result)


@app.post("/api/process/{method_key}")
async def process(
    method_key: str,
    request: Request,
    audio: UploadFile | None = File(None),
    method_id: str = Form(""),
    parameters: str = Form("{}"),
):
    """标准前端契约接口：单音频输入，同步返回保护后音频与 JSON 处理报告。"""
    adapter = ADAPTERS.get(method_key)
    if adapter is None:
        return _contract_error(404, f"未知方法接口：{method_key}")
    if method_id and method_id != method_key and not method_id.endswith(f"_{method_key}"):
        return _contract_error(400, f"method_id 与接口不一致：{method_id} -> {method_key}")
    try:
        cfg = json.loads(parameters or "{}")
        if not isinstance(cfg, dict):
            raise ValueError
    except ValueError:
        return _contract_error(400, "parameters 必须是 JSON 对象")
    if audio is None or not audio.filename:
        return _contract_error(400, "缺少音频文件字段 audio")
    try:
        suffix = _suffix(audio.filename)
    except HTTPException as exc:
        return _contract_error(exc.status_code, str(exc.detail))

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    upload_path = job_dir / f"input{suffix}"
    try:
        await _save_upload(audio, upload_path)
    except HTTPException as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        return _contract_error(exc.status_code, str(exc.detail))
    cleanup_jobs()

    try:
        result = await run_in_threadpool(adapter.protect, upload_path, cfg, job_dir)
    except AdapterError as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        return _contract_error(400, str(exc))
    except AdapterBusy as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        return _contract_error(503, str(exc))
    except Exception as exc:  # noqa: BLE001
        log.exception("process failed")
        shutil.rmtree(job_dir, ignore_errors=True)
        return _contract_error(500, f"处理失败：{exc}")

    result.update({
        "job_id": job_id,
        "method": method_key,
        "filename": audio.filename,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "audio": {
            "original": f"/api/jobs/{job_id}/audio/original",
            "watermarked": f"/api/jobs/{job_id}/audio/watermarked",
        },
    })
    result.setdefault("simulated", False)
    (job_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    base = str(request.base_url).rstrip("/")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(audio.filename).stem).strip("._") or "audio"
    audio_labels = {
        "melshield": "添加 MelShield 水印后的语音",
        "pop": "添加 POP 保护扰动后的语音",
        "aware": "添加 AWARE 水印后的语音",
    }
    artifacts = [
        {
            "kind": "audio",
            "label": audio_labels.get(method_key, "保护后的语音"),
            "filename": f"{stem}_{method_key}_protected.wav",
            "url": f"{base}/api/jobs/{job_id}/audio/watermarked",
        },
        {
            "kind": "json",
            "label": "处理报告（JSON）",
            "filename": f"{job_id}_{method_key}_report.json",
            "url": f"{base}/api/jobs/{job_id}/report",
        },
    ]
    return JSONResponse({"message": _process_message(result, method_key), "artifacts": artifacts})


@app.post("/api/verify")
async def verify(
    file: UploadFile = File(...),
    job_id: str = Form(...),
):
    job_dir = _job_dir(job_id)
    result_path = job_dir / "result.json"
    if not result_path.is_file():
        raise HTTPException(status_code=404, detail="任务结果缺失")
    job_result = json.loads(result_path.read_text(encoding="utf-8"))
    adapter = _adapter(job_result.get("method", ""))

    suffix = _suffix(file.filename)
    upload_path = job_dir / f"verify{suffix}"
    await _save_upload(file, upload_path)
    try:
        outcome = await run_in_threadpool(adapter.verify, upload_path, job_dir, job_result)
    except AdapterError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except AdapterBusy as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:  # noqa: BLE001
        log.exception("verify failed")
        raise HTTPException(status_code=500, detail=f"验证失败：{exc}")
    finally:
        upload_path.unlink(missing_ok=True)

    outcome.update({"job_id": job_id, "method": job_result.get("method")})
    return JSONResponse(outcome)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job_dir = _job_dir(job_id)
    result_path = job_dir / "result.json"
    if not result_path.is_file():
        raise HTTPException(status_code=404, detail="任务结果缺失")
    return JSONResponse(json.loads(result_path.read_text(encoding="utf-8")))


@app.get("/api/jobs/{job_id}/report")
def get_report(job_id: str):
    job_dir = _job_dir(job_id)
    result_path = job_dir / "result.json"
    if not result_path.is_file():
        raise HTTPException(status_code=404, detail="任务结果缺失")
    return FileResponse(result_path, media_type="application/json")


@app.get("/api/jobs/{job_id}/audio/{kind}")
def get_audio(job_id: str, kind: str, download: int = 0):
    if kind not in {"original", "watermarked"}:
        raise HTTPException(status_code=404, detail="未知音频类型")
    job_dir = _job_dir(job_id)
    path = job_dir / f"{kind}.wav"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="音频不存在")
    filename = f"{job_id}_{kind}.wav" if download else None
    return FileResponse(path, media_type="audio/wav", filename=filename)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)