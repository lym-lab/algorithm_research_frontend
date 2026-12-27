# -*- coding: utf-8 -*-
"""情感保持语音匿名化 HTTP 服务（课程平台接入规范）。

启动：
    python server.py            # 默认 http://127.0.0.1:8000
    python server.py --port 8001

接口：
    POST /process   multipart/form-data
        - source_audio : 上传的源语音文件（WAV/MP3/FLAC/OGG/M4A）
        - method_id    : 方法 ID 字符串
        - parameters   : JSON 字符串，例如
          {"reference_emotion":"生气","seed":42,
           "pitch_strength":1.0,"rate_strength":0.9,"energy_strength":0.9}
    成功：200 + {"message":..., "artifacts":[{kind,url,label,filename},...]}
    失败：4xx/5xx + {"error":"..."}

    GET /files/<run>/<name>   结果文件下载（匿名化音频 / report.json）
    GET /health               健康检查
"""

from __future__ import annotations

import argparse
import json
import threading
import traceback
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
METHOD_ID = "emotional_speech_anonymization"

import emotional_voice_anonymizer as eva  # noqa: E402

app = FastAPI(title="Emotional Speech Anonymization Service")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)
# 结果文件：anonymizer_outputs/<run>/anonymized.wav 等
app.mount(
    "/files",
    StaticFiles(directory=str(eva.OUTPUT_ROOT)),
    name="files",
)

# 模型非线程安全：同一时刻只处理一个请求。
_process_lock = threading.Lock()

EMOTION_CHOICES = ("平静", "开心", "悲伤", "生气")
STRENGTH_KEYS = ("pitch_strength", "rate_strength", "energy_strength")
STRENGTH_DEFAULTS = {"pitch_strength": 1.0, "rate_strength": 0.9, "energy_strength": 0.9}
ALLOWED_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 与方法配置 max_mb=50 一致


def _fail(status: int, msg: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": msg})


def _parse_params(raw: str) -> dict:
    try:
        params = json.loads(raw) if raw and raw.strip() else {}
    except json.JSONDecodeError:
        raise ValueError("parameters 不是合法的 JSON 字符串。")
    if not isinstance(params, dict):
        raise ValueError("parameters 必须是 JSON 对象。")

    emotion = params.get("reference_emotion", "平静")
    if emotion not in EMOTION_CHOICES:
        raise ValueError(f"reference_emotion 必须是 {'/'.join(EMOTION_CHOICES)} 之一。")
    params["reference_emotion"] = emotion

    transcript = params.get("transcript", "")
    if not isinstance(transcript, str):
        raise ValueError("transcript 必须是字符串。")
    params["transcript"] = transcript.strip()

    seed = params.get("seed", 42)
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        raise ValueError("seed 必须是整数。")
    if not 0 <= seed <= 2**31 - 1:
        raise ValueError("seed 必须在 0 到 2147483647 之间。")
    params["seed"] = seed

    for key in STRENGTH_KEYS:
        val = params.get(key, STRENGTH_DEFAULTS[key])
        try:
            val = float(val)
        except (TypeError, ValueError):
            raise ValueError(f"{key} 必须是 0 到 1 之间的数字。")
        if not 0.0 <= val <= 1.0:
            raise ValueError(f"{key} 必须在 0 到 1 之间。")
        params[key] = val
    return params


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "method_id": METHOD_ID}


@app.post("/process")
async def process(
    request: Request,
    source_audio: UploadFile = File(...),
    method_id: str = Form(""),
    parameters: str = Form("{}"),
):
    try:
        params = _parse_params(parameters)
    except ValueError as exc:
        return _fail(400, str(exc))

    # 文件名只作为元数据，落盘用固定安全名，避免路径拼接。
    original_name = source_audio.filename or "input.wav"
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        return _fail(400, f"不支持的音频格式：{suffix or '未知'}，请上传 WAV/MP3/FLAC/OGG/M4A。")
    data = await source_audio.read()
    if not data:
        return _fail(400, "上传的音频文件为空。")
    if len(data) > MAX_UPLOAD_BYTES:
        return _fail(400, "音频超过 50 MB 上限。")

    from datetime import datetime

    run_tag = "upload_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    upload_dir = eva.OUTPUT_ROOT / run_tag
    upload_dir.mkdir(parents=True, exist_ok=True)
    input_path = upload_dir / ("input" + suffix)
    input_path.write_bytes(data)

    if not _process_lock.acquire(timeout=600):
        return _fail(503, "服务正忙，请稍后重试。")
    try:
        out_path, report, status = eva.anonymize(
            str(input_path),
            params["transcript"],
            params["reference_emotion"],
            params["seed"],
            params["pitch_strength"],
            params["rate_strength"],
            params["energy_strength"],
        )
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return _fail(500, f"处理失败：{exc}")
    finally:
        _process_lock.release()

    out_path = Path(out_path)
    run_name = out_path.parent.name
    report_path = out_path.parent / "report.json"
    artifacts = [
        {
            "kind": "audio",
            "label": "匿名化语音",
            "filename": "anonymized.wav",
            "url": f"files/{run_name}/anonymized.wav",
        },
        {
            "kind": "json",
            "label": "处理报告（韵律/情绪对比）",
            "filename": "report.json",
            "url": f"files/{run_name}/report.json",
        },
    ]
    if not report_path.exists():
        artifacts = artifacts[:1]

    message = (
        f"处理完成：情绪 {report.get('emotion_estimated_before')} → "
        f"{report.get('emotion_after')}，"
        f"时长误差 {report.get('duration_error_pct')}%。"
        f"识别文本：{report.get('transcript', '')}"
    )
    return {"message": message, "artifacts": artifacts}


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
