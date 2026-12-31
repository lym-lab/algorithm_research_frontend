"""Local platform adapter. Run with Python 3.12 and a single uvicorn worker."""
from shared import BASE
import io
import json
import math
import re
import secrets
import threading
import time
import wave
from collections import OrderedDict

import interface20 as api
import numpy as np
from scipy.io import wavfile
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from n038 import attacks
import train20
from curve import decode

METHOD = "n038_audio"
LIMIT = 1024 * 1024
TTL = 900
app = FastAPI(docs_url=None, redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
                   allow_methods=["GET", "POST"], allow_headers=["*"])
jobs = OrderedDict()
working = threading.BoundedSemaphore(1)


def pack_wav(x):
    buf = io.BytesIO()
    wavfile.write(buf, 16000, x)
    return buf.getvalue()


def parse_wav(data):
    if not 0 < len(data) <= LIMIT:
        raise ValueError("WAV 不能为空，且大小须在 1 MiB 内。")
    try:
        with wave.open(io.BytesIO(data), "rb") as f:
            if (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getcomptype()) != (1, 2, 16000, "NONE"):
                raise ValueError("请提供 16 kHz 单声道 PCM16 WAV。")
            n = f.getnframes()
            if not 64000 <= n < 128000:
                raise ValueError("单段时长需至少 4 秒且小于 8 秒。")
            x = np.frombuffer(f.readframes(n), dtype="<i2")
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError("无法读取 PCM WAV 文件。") from exc
    if len(x) != n or not np.any(x):
        raise ValueError("音频截断或全为静音。")
    return x


def perturb(marked, condition):
    if condition == "clean":
        return marked
    x = marked.astype(np.float64) / 32768
    if condition == "speed105":
        y = attacks.time_stretch(x, 1.05)
        y = np.pad(y, (0, len(x) - len(y)))
    elif condition == "lowpass4k":
        y = attacks.lowpass(x, 4000)
    elif condition == "mp3_64k":
        y = attacks.mp3(x, 64)
    else:
        raise ValueError(condition)
    return np.clip(np.floor(y * 32768), -32768, 32767).astype("<i2")


def process(data, params):
    if not isinstance(params, dict) or set(params) - {"profile", "seed", "condition"}:
        raise ValueError("参数须为仅包含 profile、seed、condition 的 JSON 对象。")
    group = params.get("profile", "csvd_select")
    seed = params.get("seed", 121)
    cond = params.get("condition", "clean")
    if group not in api.GROUPS or cond not in ("clean", "speed105", "lowpass4k", "mp3_64k"):
        raise ValueError("不支持该方法或扰动类型。")
    if type(seed) is not int or not 121 <= seed <= 130:
        raise ValueError("seed 须为 121 至 130 的整数。")
    x = parse_wav(data)
    # Same deterministic demonstration image for all profiles and conditions.
    key = int(np.random.default_rng(7200 + seed).integers(1, 65521))
    image, truth = train20.message((x, "demo", "carrier", 0), seed, key)
    marked, meta = api.embed(x, truth, seed, group)
    received = perturb(marked, cond)
    pred, raw, steps, residual = api.extract(received, meta,
                                           padded=cond == "speed105" and group in ("v4", "v5"))
    try:
        recovered = decode(pred, key)
        exact = bool(np.array_equal(image, recovered))
    except ValueError:
        recovered, exact = None, False
    mse = float(np.mean(((x.astype(float) - marked) / 32768) ** 2))
    err = int(np.count_nonzero(pred != truth))
    report = dict(method_id=METHOD, profile=group, seed=seed, epoch=20, condition=cond,
                  input_samples=len(x), bits=1024, raw_errors=int(np.count_nonzero(raw != truth)),
                  errors=err, bit_accuracy_pct=100 * (1 - err / 1024), exact_image=exact,
                  psnr_db=-10 * math.log10(mse) if mse else None, steps=int(steps),
                  residual=int(residual), image=image.tolist(),
                  recovered=None if recovered is None else recovered.tolist(),
                  model_sha256=meta["model_sha256"])
    outputs = {"marked.wav": ("audio", "嵌入水印后的音频", pack_wav(marked))}
    if cond != "clean":
        outputs["received.wav"] = ("audio", "扰动后的接收音频", pack_wav(received))
    for name, label, obj in [("report.json", "误码和整图恢复报告", report),
                             ("public.json", "配套公开参数", meta)]:
        outputs[name] = ("json", label, json.dumps(obj, indent=2, allow_nan=False).encode())
    return outputs, f"错误位 {err}/1024，水印图像" + ("完整恢复" if exact else "未完整恢复")


def purge():
    now = time.monotonic()
    while jobs and next(iter(jobs.values()))[0] <= now:
        jobs.popitem(last=False)


def error(message, code=400):
    return JSONResponse({"error": message}, status_code=code)


@app.post("/process")
async def endpoint(request: Request):
    if request.headers.get("origin") and not re.fullmatch(
            r"http://(localhost|127\.0\.0\.1)(:\d+)?", request.headers["origin"]):
        return error("仅允许本机前端访问。", 403)
    size = request.headers.get("content-length", "")
    if not size.isdigit() or int(size) > LIMIT + 65536:
        return error("请求体过大或未提供长度。", 413)
    if not working.acquire(blocking=False):
        return error("当前正在处理另一段音频，请稍后重试。", 429)
    try:
        try:
            async with request.form(max_files=1, max_fields=2, max_part_size=4096) as form:
                if form.get("method_id") != METHOD:
                    return error("method_id 不匹配。")
                file = form.get("input_file")
                if not isinstance(file, UploadFile):
                    return error("请上传 input_file 音频文件。")
                payload = await file.read(LIMIT + 1)
                params = json.loads(form.get("parameters", "{}"))
        except Exception:
            return error("无法解析表单，请检查文件和参数 JSON。")
        try:
            outputs, msg = await run_in_threadpool(process, payload, params)
        except FileNotFoundError:
            return error("缺少模型，请先在服务端安装本地权重。", 503)
        except RuntimeError:
            return error("请检查 FFmpeg 和 libmp3lame，或选择无扰动。", 503)
        except ValueError as exc:
            return error(str(exc))
        except Exception:
            return error("处理未完成，请检查音频格式、服务环境及模型。", 500)
        purge()
        token = secrets.token_urlsafe(18)
        jobs[token] = (time.monotonic() + TTL, outputs)
        while len(jobs) > 32:
            jobs.popitem(last=False)
        return {"message": msg, "artifacts": [
            dict(kind=kind, label=label, filename=name, url=f"/files/{token}/{name}")
            for name, (kind, label, _) in outputs.items()]}
    finally:
        working.release()


@app.get("/files/{token}/{name}")
async def result(token: str, name: str):
    purge()
    if token not in jobs or name not in jobs[token][1]:
        return error("文件不存在或已过期。", 404)
    kind, _, data = jobs[token][1][name]
    return Response(data, media_type="audio/wav" if kind == "audio" else "application/json",
                    headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8038, access_log=False)
