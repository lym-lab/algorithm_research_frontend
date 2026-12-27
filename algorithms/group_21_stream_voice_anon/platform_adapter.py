# -*- coding: utf-8 -*-
"""平台接入适配层：把 Stream-Voice-Anon 现有 /anonymize(二进制 wav) 能力，
包装成课程平台约定的 /process JSON 契约。

平台契约（见《算法接入规范》）：
  POST  /process   multipart/form-data
    素材字段: src(必填)、ref/ref2/ref3(可选)  —— 字段名与 public/methods/*.json 的 inputs.name 一致
    method_id:    字符串
    parameters:   JSON 字符串，例如 {"alpha":0.8,"delay":2}
  成功返回 JSON：
    {"message": "...", "artifacts": [{"kind":"audio","label":"...","filename":"...","url":"http://.../platform_files/xxx.wav"}]}

用法（在你的 app.py 末尾加两行，复用已加载的模型，避免二次占显存）：
    from platform_adapter import register_platform_routes
    register_platform_routes(app, lambda: wrapper, DEFAULT_REF)

环境变量：
    PLATFORM_OUT_DIR   结果文件目录（默认 platform_outputs），会以 /platform_files 静态暴露
    PUBLIC_BASE_URL    对外基地址，如 http://1.92.108.183:8000（必须能公网访问，供平台下载结果）
"""
import os
import json
import uuid
import shutil
import tempfile
from pathlib import Path

from fastapi import UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles

OUT_DIR = os.environ.get("PLATFORM_OUT_DIR", "platform_outputs")
PUBLIC_BASE = os.environ.get("PUBLIC_BASE_URL", "").rstrip("/")


def _save(upload, dirpath, name):
    p = os.path.join(dirpath, name)
    with open(p, "wb") as f:
        f.write(upload.file.read())
    return p


def register_platform_routes(app, get_wrapper, default_ref):
    """把 /process 路由与 /platform_files 静态目录挂到同一个 FastAPI app 上。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    app.mount("/platform_files", StaticFiles(directory=OUT_DIR), name="platform_files")

    @app.post("/process")
    async def process(
        method_id: str = Form("group_21_stream_voice_anon"),
        parameters: str = Form("{}"),
        src: UploadFile = File(...),
        ref: UploadFile = File(None),
        ref2: UploadFile = File(None),
        ref3: UploadFile = File(None),
    ):
        wrapper = get_wrapper()
        if wrapper is None:
            raise HTTPException(503, "model not loaded yet")

        try:
            params = json.loads(parameters) if parameters else {}
        except Exception:
            raise HTTPException(400, "parameters 不是合法 JSON")

        try:
            alpha = float(params.get("alpha", 0.8))
            delay = int(params.get("delay", 2))
        except Exception:
            raise HTTPException(400, "alpha/delay 类型错误")
        if not (0.0 <= alpha <= 1.0):
            raise HTTPException(400, "alpha must be in [0, 1]")
        if delay not in range(9):
            raise HTTPException(400, "delay must be in [0, 8]")

        tmpdir = tempfile.mkdtemp(prefix="sva_platform_")
        try:
            src_path = _save(src, tmpdir, "src.wav")
            ref_uploads = [r for r in (ref, ref2, ref3) if r is not None]
            if ref_uploads:
                ref_paths = [_save(r, tmpdir, f"ref_{i}.wav") for i, r in enumerate(ref_uploads)]
            else:
                ref_paths = [default_ref]

            out_dir = os.path.join(tmpdir, "out")
            os.makedirs(out_dir, exist_ok=True)
            wrapper.infer(src_path, ref_paths, out_dir=out_dir, delay=delay, alpha=alpha)

            outs = list(Path(out_dir).glob("*.wav"))
            if not outs:
                raise HTTPException(500, "no output generated")

            fname = f"{uuid.uuid4().hex}.wav"
            dst = os.path.join(OUT_DIR, fname)
            shutil.copy(str(outs[0]), dst)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        url = f"{PUBLIC_BASE}/platform_files/{fname}" if PUBLIC_BASE else f"/platform_files/{fname}"
        return {
            "message": "匿名化完成",
            "artifacts": [
                {
                    "kind": "audio",
                    "label": f"匿名化音频（alpha={alpha}, delay={delay}）",
                    "filename": "anonymized.wav",
                    "url": url,
                }
            ],
        }
