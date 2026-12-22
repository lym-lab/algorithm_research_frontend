# -*- coding: utf-8 -*-
"""Standalone demo backend for the final presentation.

This file exists because the sandbox cannot modify the pre-existing app.py /
anonymize.py.  It keeps the same HTTP contract as app.py, but replaces the
audio loader with soundfile so the request does not hang on librosa's first
numba JIT compilation in this environment.
"""

import json
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import anonymize
from anonymize import anonymize_audio, resolve_backend


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def _demo_load_audio(input_path):
    y, sr = sf.read(str(input_path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return np.ascontiguousarray(y, dtype=np.float32), int(sr)


anonymize._load_audio = _demo_load_audio


app = FastAPI(title="Speaker Anonymization Demo", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.get("/health")
def health():
    return {"status": "ok"}


def _cleanup_outputs(max_age_seconds=1800):
    now = time.time()
    try:
        for path in OUTPUT_DIR.iterdir():
            if path.is_file() and now - path.stat().st_mtime > max_age_seconds:
                path.unlink(missing_ok=True)
    except OSError:
        pass


@app.post("/anonymize")
async def anonymize(
    request: Request,
    audio: UploadFile = File(...),
    method_id: str = Form(""),
    parameters: str = Form("{}"),
):
    parameters = parameters.lstrip("\ufeff")
    try:
        params = json.loads(parameters or "{}")
    except json.JSONDecodeError:
        return JSONResponse(status_code=400, content={"error": "parameters is not valid JSON"})

    try:
        alpha = float(params.get("alpha", 0.5))
    except (TypeError, ValueError):
        return JSONResponse(status_code=400, content={"error": "alpha must be a number"})

    gender = str(params.get("gender", "male"))
    if alpha < 0.1 or alpha > 1.0:
        return JSONResponse(status_code=400, content={"error": "alpha must be between 0.1 and 1.0"})
    if gender not in ("male", "female"):
        return JSONResponse(status_code=400, content={"error": "gender must be male or female"})

    backend_used = "passthrough" if abs(alpha - 1.0) < 1e-9 else resolve_backend(None)
    _cleanup_outputs()

    work_dir = Path(tempfile.mkdtemp(prefix="anonymize_input_"))
    suffix = Path(audio.filename or "").suffix.lower() or ".wav"
    input_path = work_dir / ("input_%s%s" % (uuid.uuid4().hex, suffix))
    output_name = "%s.wav" % uuid.uuid4().hex
    output_path = OUTPUT_DIR / output_name

    try:
        content = await audio.read()
        input_path.write_bytes(content)
        anonymize_audio(str(input_path), str(output_path), alpha=alpha, gender=gender)
        return {
            "message": "处理完成（后端：%s）" % backend_used,
            "backend": backend_used,
            "artifacts": [
                {
                    "kind": "audio",
                    "label": "匿名化后语音",
                    "filename": "anonymized.wav",
                    "url": "http://%s/outputs/%s" % (request.headers.get("host"), output_name),
                }
            ],
        }
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": "处理失败：%s" % exc})
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8080)
