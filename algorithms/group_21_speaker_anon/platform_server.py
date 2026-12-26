#!/usr/bin/env python3
"""
平台接入适配服务（说话人匿名化）。

在现有 Gradio 应用之上提供课程平台要求的 `POST /process` 接口，
同时把原 Gradio 演示界面继续挂在根路径 `/`，且模型只加载一次（复用 gradio_app.infer）。

接口契约（multipart/form-data）：
  - audio      : 音频文件
  - method_id  : 方法 ID（可选，默认 group_21_speaker_anon）
  - parameters : JSON 字符串，例如 {"offset_mode":"80_120"}

返回：
  {"message":"匿名化完成","artifacts":[{"kind":"audio","label":"匿名化语音","filename":"...","url":"..."}],"info":"..."}

启动（在含 models/ 的工作目录下）：
  PUBLIC_BASE_URL=http://1.92.108.183:7860 \
  /root/miniconda3/envs/anon/bin/python -m uvicorn platform_server:app --host 0.0.0.0 --port 7860
"""
import os
import json
import uuid
import tempfile
import threading
import traceback
from pathlib import Path

import soundfile
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

import gradio as gr
import gradio_app as ga

BASE_URL = os.environ.get("PUBLIC_BASE_URL", "http://1.92.108.183:7860").rstrip("/")
OUT_DIR = Path(os.environ.get("PLATFORM_OUT_DIR", "platform_outputs")).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 平台 select 值 -> gradio_app 的 5 档偏移 key
MODE_MAP = {
    "off": "off（关闭克隆）",
    "none": "none（精确克隆）",
    "95_105": "95,105（±5%）",
    "90_110": "90,110（±10%）",
    "80_120": "80,120（±20%）",
}
DEFAULT_MODE = "none"

print("[platform] 加载模型 ...", flush=True)
ga.load_all_models(device_id=int(os.environ.get("GPU_ID", "0")))
print("[platform] 模型加载完成", flush=True)

_INFER_LOCK = threading.Lock()

app = FastAPI(title="Speaker Anonymization Platform Adapter")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

app.mount("/files", StaticFiles(directory=str(OUT_DIR)), name="files")


@app.get("/health")
def health():
    return {"status": "ok", "service": "speaker-anon-adapter"}


@app.post("/process")
async def process(
    audio: UploadFile = File(...),
    method_id: str = Form("group_21_speaker_anon"),
    parameters: str = Form("{}"),
):
    try:
        params = json.loads(parameters or "{}")
    except Exception:
        return JSONResponse(status_code=400, content={"error": "parameters 不是合法 JSON"})

    mode_code = str(params.get("offset_mode", DEFAULT_MODE))
    mode = MODE_MAP.get(mode_code)
    if mode is None:
        return JSONResponse(
            status_code=400,
            content={"error": "不支持的 offset_mode: %s，可选 %s" % (mode_code, list(MODE_MAP))},
        )

    suffix = Path(audio.filename or "input.wav").suffix or ".wav"
    fd, tmp_path = tempfile.mkstemp(suffix=suffix, dir=str(OUT_DIR))
    os.close(fd)
    try:
        with open(tmp_path, "wb") as f:
            f.write(await audio.read())

        def _run():
            # TTS 内部有共享状态，串行执行
            with _INFER_LOCK:
                return ga.infer(tmp_path, mode)

        result, info = await run_in_threadpool(_run)
        if result is None:
            return JSONResponse(status_code=400, content={"error": info})

        sr, wav = result
        out_name = uuid.uuid4().hex + ".wav"
        out_path = OUT_DIR / out_name
        soundfile.write(str(out_path), wav, int(sr))
        return {
            "message": "匿名化完成",
            "artifacts": [
                {
                    "kind": "audio",
                    "label": "匿名化语音",
                    "filename": out_name,
                    "url": "%s/files/%s" % (BASE_URL, out_name),
                }
            ],
            "info": info,
        }
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": "%s: %s" % (type(e).__name__, e)})
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


# 保留原 Gradio 演示界面在根路径（/process、/files、/health 已先注册，优先匹配）
try:
    demo = ga.build_ui()
    app = gr.mount_gradio_app(app, demo, path="/")
    print("[platform] Gradio UI 已挂载到 /", flush=True)
except Exception as e:
    print("[platform] Gradio UI 挂载失败（不影响 /process）: %s" % e, flush=True)
