# -*- coding: utf-8 -*-
"""语音匿名化 Web 服务（FastAPI），对接前端“算法接入规范”。

前端会以 multipart/form-data 向 /anonymize 发送：
- 素材文件：字段名与方法配置 inputs[].name 一致（本项目为 audio）
- method_id：方法 ID 字符串
- parameters：JSON 字符串，例如 {"alpha": 0.5, "gender": "male"}

本服务按规范返回 JSON：
{"message": "...", "artifacts": [{"kind": "audio", "url": "...", "label": "...", "filename": "..."}]}

结果文件保存在 outputs/ 目录，通过 /outputs 静态路由提供下载，并允许前端跨域访问。
上传的原始音频写入系统临时目录，请求结束即清理，不在仓库根目录留临时文件。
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

from anonymize import anonymize_audio, resolve_backend


# 演示修复：anonymize._load_audio 原本使用 librosa.load，在当前环境中会触发
# numba 首次 JIT 编译，导致 /anonymize 请求长时间卡住。这里只替换音频读取函数，
# 不改动 anonymize.py 的正式算法逻辑。
def _demo_load_audio(input_path):
    y, sr = sf.read(input_path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return np.ascontiguousarray(y, dtype=np.float32), int(sr)


import anonymize

anonymize._load_audio = _demo_load_audio


# Plan 4 demo safeguard (revertible via backups/app.py.before_plan4):
# 1) keep the original spectral tail above alpha*Nyquist so fricatives survive;
# 2) optional floor on synthesized F0 so low male voices stay intelligible.
DEMO_KEEP_HIGH_TAIL = True
DEMO_F0_FLOOR = 80.0  # set to None to disable the F0 floor


def _demo_warp_spectral_envelope(sp, alpha):
    n = sp.shape[1]
    grid = np.linspace(0.0, 1.0, n, dtype=np.float64)
    pos = grid / alpha
    valid = pos <= 1.0
    out = sp.copy()
    for t in range(sp.shape[0]):
        out[t, valid] = np.interp(pos[valid], grid, sp[t])
    return out


_original_interp_f0 = anonymize._interp_f0_to_world


def _demo_interp_f0_to_world(t_pw, f0_times, f0, alpha, f0_pw):
    out = _original_interp_f0(t_pw, f0_times, f0, alpha, f0_pw)
    if DEMO_F0_FLOOR is not None:
        voiced = out > 0.0
        out[voiced] = np.maximum(out[voiced], DEMO_F0_FLOOR)
    return out


if DEMO_KEEP_HIGH_TAIL:
    anonymize._warp_spectral_envelope = _demo_warp_spectral_envelope
anonymize._interp_f0_to_world = _demo_interp_f0_to_world


# 结果文件目录（已加入 .gitignore 的 outputs/）
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


app = FastAPI(title="语音匿名化服务", version="1.0.0")

# 前端运行在 127.0.0.1:5173，接口在 127.0.0.1:8080，需要允许跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 结果文件静态下载路由
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")


@app.get("/health")
def health():
    """健康检查接口。"""
    return {"status": "ok"}


def _cleanup_outputs(max_age_seconds: int = 1800):
    """清理 outputs/ 中超过保留期的结果文件，避免无限累积。"""
    now = time.time()
    try:
        for path in Path(OUTPUT_DIR).iterdir():
            if path.is_file() and now - path.stat().st_mtime > max_age_seconds:
                path.unlink(missing_ok=True)
    except OSError:
        # 清理失败不影响主流程
        pass


@app.post("/anonymize")
async def anonymize(
    request: Request,
    audio: UploadFile = File(...),
    method_id: str = Form(""),
    parameters: str = Form("{}"),
):
    """接收音频与参数，返回匿名化结果文件地址。"""
    # 去掉可能存在的 UTF-8 BOM，避免 json.loads 解析失败
    parameters = parameters.lstrip("\ufeff")

    # 解析前端发来的 parameters JSON 字符串
    try:
        params = json.loads(parameters or "{}")
    except json.JSONDecodeError:
        return JSONResponse(status_code=400, content={"error": "parameters 不是合法的 JSON。"})

    try:
        alpha = float(params.get("alpha", 0.5))
    except (TypeError, ValueError):
        return JSONResponse(status_code=400, content={"error": "alpha 必须是数字。"})

    gender = str(params.get("gender", "male"))
    if alpha < 0.1 or alpha > 1.0:
        return JSONResponse(status_code=400, content={"error": "alpha 必须在 0.1 到 1.0 之间。"})
    if gender not in ("male", "female"):
        return JSONResponse(status_code=400, content={"error": "gender 只能是 male 或 female。"})

    # 记录实际使用的后端；alpha=1.0 时直接透传原波形，不经过声码器
    if abs(alpha - 1.0) < 1e-9:
        backend_used = "passthrough"
    else:
        backend_used = resolve_backend(None)

    # 先清理过期的历史结果文件
    _cleanup_outputs()

    # 上传内容写入独立临时目录，处理完删除；结果文件写入 outputs/ 供下载
    work_dir = tempfile.mkdtemp(prefix="anonymize_input_")
    suffix = Path(audio.filename or "").suffix.lower() or ".wav"
    input_path = os.path.join(work_dir, f"input_{uuid.uuid4().hex}{suffix}")
    output_name = f"{uuid.uuid4().hex}.wav"
    output_path = os.path.join(OUTPUT_DIR, output_name)

    try:
        content = await audio.read()
        with open(input_path, "wb") as f:
            f.write(content)

        anonymize_audio(input_path, output_path, alpha=alpha, gender=gender)

        return {
            "message": f"匿名化处理完成（后端：{backend_used}）。",
            "backend": backend_used,
            "artifacts": [
                {
                    "kind": "audio",
                    "label": "匿名化后语音",
                    "filename": "anonymized.wav",
                    "url": f"http://{request.headers.get('host')}/outputs/{output_name}",
                }
            ],
        }
    except Exception as exc:  # noqa: BLE001 统一返回 500 与可读错误
        return JSONResponse(status_code=500, content={"error": f"处理失败：{exc}"})
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
