"""Local HTTP adapter for the course platform. Start with python api.py."""
import json
import logging
import secrets
from collections import OrderedDict
from pathlib import Path
from time import monotonic

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from watermark_engine import CHECKPOINT_DIR, MAX_WAV_BYTES, MODELS, process_audio

METHOD = "a050_speech_watermark"
DIST = Path(__file__).resolve().parents[2] / "dist"
PORT = 8016
MAX_REQUEST = MAX_WAV_BYTES + 64 * 1024
ORIGINS = [f"http://{host}:{port}" for host in ("127.0.0.1", "localhost")
           for port in (5173, 4173, PORT)]
app = FastAPI(title="A050 语音水印", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type", "Range"])
# One local worker. Only the event loop accesses this bounded result cache.
results = OrderedDict()
TTL = 15 * 60
MAX_JOBS = 12
torch.set_num_threads(min(2, torch.get_num_threads()))


def purge():
    now = monotonic()
    while results and next(iter(results.values()))[0] <= now:
        results.popitem(last=False)


def error(status, detail):
    return JSONResponse({"error": detail}, status_code=status)


@app.get("/health")
async def health():
    return {"method_id": METHOD, "models": [
        name for name in MODELS if (CHECKPOINT_DIR / f"{name}.pt").is_file()
    ]}


@app.post("/process")
async def process(request: Request):
    if request.headers.get("origin") not in (None, *ORIGINS):
        return error(403, "请从本机课程平台打开本方法。")
    length = request.headers.get("content-length", "")
    if not length.isdigit() or len(length) > 10:
        return error(411, "请使用带文件长度的表单上传。")
    if int(length) > MAX_REQUEST:
        return error(413, "上传文件不能超过 12 MiB。")
    try:
        async with request.form(max_files=1, max_fields=2, max_part_size=4096) as form:
            if form.get("method_id") != METHOD:
                return error(400, "方法 ID 与语音水印服务不匹配。")
            upload = form.get("input_file")
            if not isinstance(upload, UploadFile):
                return error(400, "请上传一段 WAV 语音。")
            opts = json.loads(form.get("parameters", ""))
            if not isinstance(opts, dict) or set(opts) != {"text", "model", "attack"} or not all(
                isinstance(v, str) for v in opts.values()
            ):
                return error(400, "请填写水印文本、模型和干扰方式。")
            data = await upload.read(MAX_WAV_BYTES + 1)
    except (HTTPException, ValueError, TypeError, RecursionError):
        return error(400, "无法解析上传表单或参数 JSON。")
    try:
        marked, attacked, report = await run_in_threadpool(process_audio, data, **opts)
    except FileNotFoundError as exc:
        return error(503, str(exc))
    except ValueError as exc:
        return error(422, str(exc))
    except Exception:
        logging.exception("A050 inference failed")
        return error(500, "处理失败，请检查模型文件及服务端日志。")

    files = {"watermarked.wav": ("audio", "含水印语音", marked)}
    if attacked is not None:
        files["attacked.wav"] = ("audio", "施加干扰后的语音", attacked)
    files["report.json"] = ("json", "提取结果与分块误码率",
                            json.dumps(report, ensure_ascii=False, allow_nan=False,
                                       indent=2).encode("utf-8"))
    purge()
    token = secrets.token_urlsafe(18)
    results[token] = (monotonic() + TTL, files)
    if len(results) > MAX_JOBS:
        results.popitem(last=False)
    artifacts = [{"kind": kind, "label": label, "filename": name,
                  "url": f"/results/{token}/{name}"}
                 for name, (kind, label, _) in files.items()]
    readable = "".join(c if c.isprintable() else "�" for c in report["extracted_text"])
    if report["error_bits"] and ("�" in readable or len(readable) > 32):
        summary = "部分比特出错，完整提取文本见报告"
    else:
        summary = f"提取文本「{readable}」"
    message = (f'{summary} · BER {report["ber_percent"]:.2f}%'
               f'（{report["error_bits"]}/512 位错误）')
    if attacked is not None:
        message += ' · 以下为干扰前音质'
    if report["pesq"] is not None:
        message += f' · PESQ {report["pesq"]:.2f}'
    if report["snr_db"] is not None:
        message += f' · SNR {report["snr_db"]:.2f} dB'
    return {"message": message, "artifacts": artifacts}


@app.get("/results/{token}/{name}")
async def artifact(token: str, name: str):
    purge()
    files = results.get(token, (0, {}))[1]
    if name not in files:
        return error(404, "结果不存在或已过期，请重新处理。")
    kind, _, data = files[name]
    return Response(data, media_type="audio/wav" if kind == "audio" else "application/json",
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


if DIST.joinpath("index.html").is_file():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="platform")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, access_log=False)
