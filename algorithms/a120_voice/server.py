"""Loopback-only interface for the course platform. One in-flight synthesis."""
import asyncio
import io
import json
import logging
import secrets
import sys
import threading
import webbrowser
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException

from infer import MAX_BYTES, RATE, as_wav, decode, options, run

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
ORIGINS = [f"http://{host}:{port}" for host in ("localhost", "127.0.0.1")
           for port in (8120, 5173, 4173)]
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
busy = threading.Lock()
results = {}
TTL = 600
DIST = Path(__file__).resolve().parents[2] / "dist"


def error(msg, status=400):
    return JSONResponse({"error": msg}, status_code=status)


@app.exception_handler(HTTPException)
@app.exception_handler(RequestValidationError)
async def http_error(request, exc):
    return error("地址不存在或结果已过期。" if getattr(exc, "status_code", 400) == 404
                 else "请求格式无效，请重新选择录音。", getattr(exc, "status_code", 400))


def compare(waves):
    image = Image.new("RGB", (1080, 480), "#f7f9fc")
    pen = ImageDraw.Draw(image)
    big = ImageFont.load_default(size=24)
    small = ImageFont.load_default(size=18)
    pen.text((32, 20), "A120   /   Waveform comparison", fill="#173451", font=big)
    pen.text((860, 24), f"{len(waves[0]) / RATE:.2f} s    /    16 kHz", fill="#46617c", font=small)
    for j, (title, color) in enumerate([("Original", "#496782"), ("Reconstruction", "#116eaf"),
                                         ("Modified", "#007961")]):
        mid = 122 + j * 138
        pen.text((30, mid - 12), title, fill=color, font=small)
        pen.line((193, mid, 1048, mid), fill="#d2dbe6")
        signal = waves[j] / np.max(np.abs(waves[j]))
        for i, frames in enumerate(np.array_split(signal, 856)):
            pen.line((193 + i, mid - 57 * frames.max(), 193 + i, mid - 57 * frames.min()), fill=color)
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def process_audio(data, params):
    model, spec, clip = options(params)
    original = decode(data)
    try:
        baseline, changed = run(original, params)
    except FileNotFoundError as exc:
        return error(str(exc) if str(exc).startswith("缺少") else "未找到模型资源，请检查模型包。", 503)
    except ValueError as exc:
        if str(exc).startswith(("预测频谱", "未能提取", "无法提取", "未生成")):
            return error(str(exc), 422)
        raise RuntimeError("生成器未能处理此录音") from exc
    names = {"secondary": "次子空间", "primary": "主子空间", "residual": "残差子空间"}
    label = "FACodec" if model == "facodec" else "Diff-HierVC"
    status = f"{label} · {names[params['space']]} · K = {spec[1]} · {len(original)/RATE:.2f} 秒"
    if model == "diffhiervc":
        status += " · 音高限制已开启" if clip else " · 原始音高预测"
    token = secrets.token_urlsafe(20)
    files = {
        "reconstruction.wav": ("重合成 · 保留身份向量", "audio/wav", as_wav(baseline)),
        f"{model}_{params['space']}_{spec[1]}.wav": ("修改后 · K = " + str(spec[1]), "audio/wav", as_wav(changed)),
        "comparison.png": ("波形对照 · 各行独立归一化", "image/png", compare((original, baseline, changed))),
    }
    return token, files, status


@app.post("/process")
async def process(request: Request):
    if request.headers.get("origin") not in (None, *ORIGINS):
        return error("请从本机课程页面提交。", 403)
    size = request.headers.get("content-length", "")
    if not size.isdecimal() or int(size) > MAX_BYTES + 65536:
        return error("需提供文件长度，录音上限为 12 MB。", 413)
    if not busy.acquire(blocking=False):
        return error("上一段录音仍在处理中，请稍后重试。", 429)
    try:
        async with request.form(max_files=1, max_fields=2) as form:
            audio = form.get("audio")
            if form.get("method_id") != "a120_voice" or not isinstance(audio, UploadFile):
                return error("请选择 A120 方法并上传录音。")
            try:
                params = json.loads(form.get("parameters", ""))
            except (ValueError, TypeError, RecursionError):
                return error("参数需要使用 JSON 对象。")
            data = await audio.read(MAX_BYTES + 1)
        result = await run_in_threadpool(process_audio, data, params)
        if isinstance(result, Response):
            return result
        token, files, status = result
        if len(results) >= 12:
            results.pop(next(iter(results)))
        results[token] = files
        loop = asyncio.get_running_loop()
        loop.call_later(TTL, results.pop, token, None)
        return {"message": status + "。请在 10 分钟内下载。", "artifacts": [
            {"label": title, "filename": name, "kind": mime.split("/")[0],
             "url": f"/files/{token}/{name}"} for name, (title, mime, _) in files.items()
        ]}
    except ValueError as exc:
        return error(str(exc), 422)
    except HTTPException:
        raise
    except Exception:
        logging.exception("A120 inference failed")
        return error("生成失败，请确认模型包完好，或改用短一些的清晰人声。", 500)
    finally:
        busy.release()


@app.get("/files/{token}/{name}")
def download(token: str, name: str):
    item = results.get(token, {}).get(name)
    if item is None:
        return error("结果已过期，请重新处理。", 404)
    _, mime, payload = item
    return Response(payload, media_type=mime, headers={"Cache-Control": "no-store",
                    "Content-Disposition": f'inline; filename="{name}"'})


@app.get("/health")
def health():
    from assets_path import paths
    return {"method": "a120_voice", "busy": busy.locked(),
            "files_present": {m: all(p.is_file() for p in paths(m).values())
                              for m in ("facodec", "diffhiervc")}}


if DIST.joinpath("index.html").exists():
    app.mount("/", StaticFiles(directory=DIST, html=True))


if __name__ == "__main__":
    if "--open" in sys.argv and DIST.joinpath("index.html").exists():
        threading.Timer(1.5, webbrowser.open, args=("http://127.0.0.1:8120/#/methods/a120_voice",)).start()
    uvicorn.run(app, host="127.0.0.1", port=8120, access_log=False)
