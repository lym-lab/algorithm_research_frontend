"""统一算法服务入口。

一个 FastAPI 应用承载三个方法（目前只有 A040），每个方法一个 POST 端点，
返回体形状完全一致，前端只认这一套契约：

    POST /a040/process   multipart/form-data
      input_file : 音频文件
      method_id  : "a040_latentmark"
      parameters : '{"mode":"embed","codec_view":"snac_24","attack":"none"}'
    -> 200 {"message": ..., "artifacts": [{kind,label,filename,url}, ...]}
    -> 非 200 {"error": "用户能看懂的原因"}

三个容易踩的工程点：
  1. artifacts 的 url 用相对地址，按接口 URL 解析 —— 换公网 IP 不用改返回体。
  2. CORS 必须开，而且 /files 静态目录也在同一个应用里，跨域下载才不会被拦。
  3. 失败时返回 {"error": ...}，不是 FastAPI 默认的 {"detail": ...}。
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from a040_service import A040Service, available_attacks, available_views
from a003_service import A003Service
from a007_service import A007Service
from common import OUT_DIR, ServiceError, cleanup_outputs, new_run_dir, save_upload

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("service")

METHOD_ID = "a040_latentmark"
METHOD_ID_A003 = "a003_voiceguard"
METHOD_ID_A007 = "a007_audioqr"
METHOD_IDS = [METHOD_ID, METHOD_ID_A003, METHOD_ID_A007]

app = FastAPI(title="内容保护算法服务", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

app.mount("/files", StaticFiles(directory=str(OUT_DIR)), name="files")

_service: A040Service | None = None
_service_a003: A003Service | None = None
_service_a007: A007Service | None = None


def get_service() -> A040Service:
    global _service
    if _service is None:
        _service = A040Service()
        log.info("A040 service ready on device=%s", _service.device)
    return _service


def get_service_a003() -> A003Service:
    global _service_a003
    if _service_a003 is None:
        _service_a003 = A003Service()
        log.info("A003 service ready on device=%s", _service_a003.device)
    return _service_a003


def get_service_a007() -> A007Service:
    global _service_a007
    if _service_a007 is None:
        _service_a007 = A007Service()
        log.info("A007 service ready on device=%s", _service_a007.device)
    return _service_a007


@app.on_event("startup")
def on_startup() -> None:
    removed = cleanup_outputs(max_age_hours=24.0)
    log.info("cleaned %d expired result folders", removed)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "methods": METHOD_IDS}


@app.get("/a040/capabilities")
def capabilities() -> Dict[str, Any]:
    return {"views": available_views(), "attacks": available_attacks()}


@app.post("/a040/process")
def a040_process(
    input_file: UploadFile = File(...),
    method_id: str = Form(...),
    parameters: str = Form("{}"),
):
    if method_id != METHOD_ID:
        return JSONResponse(status_code=400,
                            content={"error": f"method_id 应为 {METHOD_ID}，收到 {method_id}。"})
    try:
        params = json.loads(parameters or "{}")
        if not isinstance(params, dict):
            raise ServiceError("parameters 必须是 JSON 对象。")
    except json.JSONDecodeError:
        return JSONResponse(status_code=400, content={"error": "parameters 不是合法的 JSON。"})

    upload_path = None
    try:
        data = input_file.file.read()
        upload_path = save_upload(data, input_file.filename)
        run_dir = new_run_dir()
        result = get_service().process(
            audio_path=upload_path,
            original_name=input_file.filename or "unknown",
            params=params,
            run_dir=run_dir,
        )
        return result
    except ServiceError as exc:
        log.warning("request rejected: %s", exc.message)
        return JSONResponse(status_code=exc.status, content={"error": exc.message})
    except Exception as exc:  # 不把堆栈漏给前端
        log.exception("processing failed")
        return JSONResponse(status_code=500,
                            content={"error": f"处理失败：{type(exc).__name__}: {exc}"})
    finally:
        if upload_path is not None:
            upload_path.unlink(missing_ok=True)


@app.post("/a003/process")
def a003_process(
    input_file: UploadFile = File(...),
    content_file: UploadFile | None = File(None),
    method_id: str = Form(...),
    parameters: str = Form("{}"),
):
    """A003 主动防御（SampleMask）。content_file 可省略，省略时用仓库自带 content.wav。"""
    if method_id != METHOD_ID_A003:
        return JSONResponse(status_code=400,
                            content={"error": f"method_id 应为 {METHOD_ID_A003}，收到 {method_id}。"})
    try:
        params = json.loads(parameters or "{}")
        if not isinstance(params, dict):
            raise ServiceError("parameters 必须是 JSON 对象。")
    except json.JSONDecodeError:
        return JSONResponse(status_code=400, content={"error": "parameters 不是合法的 JSON。"})

    upload_path = None
    content_path = None
    try:
        upload_path = save_upload(input_file.file.read(), input_file.filename)
        if content_file is not None and content_file.filename:
            content_path = save_upload(content_file.file.read(), content_file.filename)
        run_dir = new_run_dir()
        result = get_service_a003().process(
            audio_path=upload_path,
            original_name=input_file.filename or "unknown",
            params=params,
            run_dir=run_dir,
            content_path=content_path,
        )
        return result
    except ServiceError as exc:
        log.warning("a003 request rejected: %s", exc.message)
        return JSONResponse(status_code=exc.status, content={"error": exc.message})
    except Exception as exc:  # 不把堆栈漏给前端
        log.exception("a003 processing failed")
        return JSONResponse(status_code=500,
                            content={"error": f"处理失败：{type(exc).__name__}: {exc}"})
    finally:
        for p in (upload_path, content_path):
            if p is not None:
                p.unlink(missing_ok=True)


@app.post("/a007/process")
def a007_process(
    input_file: UploadFile = File(...),
    method_id: str = Form(...),
    parameters: str = Form("{}"),
):
    """A007 AudioQR 多比特水印：embed（写入 50 位并自检）/ extract（只读第一块 50 位）。"""
    if method_id != METHOD_ID_A007:
        return JSONResponse(status_code=400,
                            content={"error": f"method_id 应为 {METHOD_ID_A007}，收到 {method_id}。"})
    try:
        params = json.loads(parameters or "{}")
        if not isinstance(params, dict):
            raise ServiceError("parameters 必须是 JSON 对象。")
    except json.JSONDecodeError:
        return JSONResponse(status_code=400, content={"error": "parameters 不是合法的 JSON。"})

    upload_path = None
    try:
        upload_path = save_upload(input_file.file.read(), input_file.filename)
        run_dir = new_run_dir()
        result = get_service_a007().process(
            audio_path=upload_path,
            original_name=input_file.filename or "unknown",
            params=params,
            run_dir=run_dir,
        )
        return result
    except ServiceError as exc:
        log.warning("a007 request rejected: %s", exc.message)
        return JSONResponse(status_code=exc.status, content={"error": exc.message})
    except Exception as exc:  # 不把堆栈漏给前端
        log.exception("a007 processing failed")
        return JSONResponse(status_code=500,
                            content={"error": f"处理失败：{type(exc).__name__}: {exc}"})
    finally:
        if upload_path is not None:
            upload_path.unlink(missing_ok=True)
