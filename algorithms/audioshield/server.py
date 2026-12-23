"""Local, single-worker HTTP adapter for the algorithm research platform."""
import asyncio
import json
import logging
import secrets
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile, File, Form
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from demo_weights import weights_directory
from inference import AudioShield, PERTURBATIONS, decode_wav

MAX_BYTES = 2 * 1024 * 1024
TTL_SECONDS = 600
MAX_RESULTS = 64


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    directory = weights_directory()
    app.state.engine = AudioShield(directory)
    app.state.busy = asyncio.Lock()
    app.state.results = {}
    yield
    app.state.results.clear()


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[f"http://{host}:{port}" for host in ("127.0.0.1", "localhost")
                   for port in (5173, 4173)],
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type", "Range"],
)


@app.exception_handler(StarletteHTTPException)
async def request_error(request, exc):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def invalid_form(request, exc):
    return JSONResponse({"error": "请提供 input_file、method_id 和 parameters。"}, status_code=422)


@app.get("/health")
async def health():
    return {"method_id": "audioshield", "weights": list(app.state.engine.perturbations)}


@app.post("/process")
async def process(request: Request, input_file: UploadFile = File(...),
                  method_id: str = Form(...), parameters: str = Form(...)):
    if method_id != "audioshield":
        raise HTTPException(400, "方法 ID 应为 audioshield。")
    try:
        params = json.loads(parameters)
    except (ValueError, RecursionError):
        raise HTTPException(400, "parameters 必须是 JSON 对象。")
    if not isinstance(params, dict) or set(params) != {"weights"}:
        raise HTTPException(422, "请只提供 weights 参数。")
    mode = params["weights"]
    if not isinstance(mode, str) or mode not in PERTURBATIONS:
        raise HTTPException(422, "请选择官方权重或本组重训权重。")
    engine = app.state.engine
    if mode not in engine.perturbations:
        raise HTTPException(503, "未安装本组重训权重，请选择官方权重，或安装 final.pth 后重启服务。")
    content = await input_file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "音频文件不能超过 2 MB。")
    try:
        samples, rate = decode_wav(content)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if app.state.busy.locked():
        raise HTTPException(429, "上一条音频仍在处理，请稍后重试。")
    async with app.state.busy:
        try:
            output = await run_in_threadpool(engine.convert, samples, rate, mode)
        except Exception as exc:
            logging.exception("AudioShield inference failed")
            raise HTTPException(500, "音频处理失败，请检查服务日志。") from exc
    if await request.is_disconnected():
        return Response(status_code=204)
    results = app.state.results
    if len(results) >= MAX_RESULTS:
        del results[next(iter(results))]
    token = secrets.token_urlsafe(24)
    results[token] = output
    asyncio.get_running_loop().call_later(TTL_SECONDS, results.pop, token, None)
    return {
        "message": "处理完成，请在 10 分钟内下载音频。",
        "artifacts": [{
            "kind": "audio", "label": "保护后的语音",
            "filename": f"audioshield-{mode}.wav", "url": f"/files/{token}.wav",
        }],
    }


@app.get("/files/{token}.wav")
async def download(token: str):
    data = app.state.results.get(token)
    if data is None:
        raise HTTPException(404, "结果不存在或已过期，请重新处理。")
    return Response(data, media_type="audio/wav", headers={"Cache-Control": "no-store"})
