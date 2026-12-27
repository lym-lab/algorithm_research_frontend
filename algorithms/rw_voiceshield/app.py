"""RW-VoiceShield FastAPI Web Service (Local & Huawei Cloud Ready)."""

import argparse
import base64
import json
import logging
import mimetypes
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from threading import Lock
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from engine import BASE_DIR, VoiceShieldService, read_audio_16k

app = FastAPI(title="RW-VoiceShield 语音防克隆主动防御系统", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=False,
)
service: Optional[VoiceShieldService] = None
inference_lock = Lock()


def get_service() -> VoiceShieldService:
    global service
    if service is None:
        service = VoiceShieldService()
    return service


def run_inference(**inputs):
    # Both routes share lazy model loading, random seeds and plotting state.
    with inference_lock:
        return get_service().run_full_demo(**inputs)


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/health")
def health():
    svc = service
    if svc is None:
        with inference_lock:
            svc = get_service()
    presets_path = BASE_DIR / "samples" / "presets.json"
    presets = json.loads(presets_path.read_text(encoding="utf-8")) if presets_path.is_file() else []
    return {
        "status": "ok",
        "device": str(svc.device),
        "models": svc.available_models(),
        "presets": presets,
        "channels": [
            {"id": "clean", "name": "无损 PCM16 (原论文条件)"},
            {"id": "mp3", "name": "MP3 有损压缩 (社交/音乐平台)"},
            {"id": "opus", "name": "OGG/Opus 压缩 (微信/语音社交)"},
            {"id": "resample_8k", "name": "8 kHz 电话信道重采样"},
            {"id": "lowpass_3k4", "name": "3.4 kHz 语音频带低通滤波"},
            {"id": "awgn_20db", "name": "20 dB 环境高斯白噪声"},
            {"id": "spectral_gate", "name": "谱门控实时降噪 (会议/社交语音增强)"},
        ],
    }


@app.post("/api/protect")
def protect_endpoint(
    model_id: str = Form("pcs_w"),
    snr_db: float = Form(20.0),
    channel: str = Form("clean"),
    run_vc: bool = Form(True),
    preset_id: Optional[str] = Form(None),
    protected_file: Optional[UploadFile] = File(None),
    content_file: Optional[UploadFile] = File(None),
    alternate_file: Optional[UploadFile] = File(None),
):
    presets_path = BASE_DIR / "samples" / "presets.json"
    presets = {p["id"]: p for p in json.loads(presets_path.read_text(encoding="utf-8"))} if presets_path.is_file() else {}
    preset = presets.get(preset_id) if preset_id else (next(iter(presets.values())) if presets else None)

    def load_input(upload: Optional[UploadFile], fallback_key: str):
        if upload is not None and upload.filename and upload.size != 0:
            return read_audio_16k(upload.file)
        if preset is not None:
            return read_audio_16k(BASE_DIR / preset[fallback_key])
        raise HTTPException(status_code=400, detail=f"请上传 {fallback_key} 音频或选择内置示例")

    try:
        prot_wav = load_input(protected_file, "protected")
        cont_wav = load_input(content_file, "content")
        alt_wav = load_input(alternate_file, "alternate")
        result = run_inference(
            model_id=model_id,
            protected_wav=prot_wav,
            content_wav=cont_wav,
            alternate_wav=alt_wav,
            snr_db=float(snr_db),
            channel=channel,
            run_vc=bool(run_vc),
        )
        return JSONResponse(result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=f"模型权重缺失：{exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


ARTIFACT_ROOT = Path(tempfile.gettempdir()) / "rw_voiceshield_artifacts"
RUN_ID = re.compile(r"[0-9a-f]{32}")
ARTIFACTS = {
    "protected_output.wav": ("audio", "保护后语音"),
    "cloned_before.wav": ("audio", "保护前克隆结果"),
    "cloned_after.wav": ("audio", "保护后克隆结果"),
    "diagnostic.png": ("image", "波形与扰动频谱"),
    "metrics.json": ("json", "音质与说话人相似度指标"),
}
artifact_lock = Lock()


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    if request.url.path.startswith("/api/platform/"):
        return JSONResponse({"error": "请上传待保护音频并检查表单字段类型"}, 422)
    return await request_validation_exception_handler(request, exc)


@app.exception_handler(StarletteHTTPException)
async def http_error(request, exc):
    if request.url.path.startswith("/api/platform/"):
        return JSONResponse({"error": str(exc.detail)}, exc.status_code, headers=exc.headers)
    return await http_exception_handler(request, exc)


def cleanup_runs():
    # Call under artifact_lock so partial runs cannot be read or evicted.
    ARTIFACT_ROOT.mkdir(mode=0o700, exist_ok=True)
    if ARTIFACT_ROOT.is_symlink():
        raise OSError("Invalid artifact directory")
    runs = sorted(
        ((path.stat().st_mtime, path) for path in ARTIFACT_ROOT.iterdir()
         if RUN_ID.fullmatch(path.name) and not path.is_symlink() and path.is_dir()),
        reverse=True,
    )
    cutoff = time.time() - 30 * 60
    for index, (modified, path) in enumerate(runs):
        if modified < cutoff or index >= 50:
            shutil.rmtree(path)


def parse_parameters(raw):
    try:
        params = json.loads(raw)
    except (ValueError, RecursionError):
        raise HTTPException(400, "parameters 必须是有效的 JSON 对象")
    if not isinstance(params, dict) or params.keys() - {"model_id", "snr_db", "channel", "run_vc"}:
        raise HTTPException(400, "parameters 应为仅包含支持参数的对象")
    model = params.get("model_id", "eot_pcs_w")
    channel = params.get("channel", "clean")
    snr = params.get("snr_db", 20.0)
    run_vc = params.get("run_vc", True)
    if model not in ("pcs_w", "pmse_w", "pcs_b", "eot_pcs_w"):
        raise HTTPException(400, "不支持的 model_id")
    if channel not in ("clean", "mp3", "opus", "resample_8k", "lowpass_3k4", "awgn_20db", "spectral_gate"):
        raise HTTPException(400, "不支持的 channel")
    if type(snr) not in (float, int) or not 10 <= snr <= 35:
        raise HTTPException(400, "snr_db 必须是 10 到 35 之间的数字")
    if not isinstance(run_vc, bool):
        raise HTTPException(400, "run_vc 必须是布尔值")
    return dict(model_id=model, channel=channel, snr_db=float(snr), run_vc=run_vc)


def platform_audio(upload, label, fallback=None):
    if upload is None:
        return read_audio_16k(BASE_DIR / "samples" / "preset_5_long10s" / fallback)
    if upload.size is not None and upload.size > 25 * 1024 * 1024:
        raise HTTPException(413, f"{label}不能超过 25 MB")
    try:
        return read_audio_16k(upload.file)
    except Exception as exc:
        raise HTTPException(422, f"{label}解码失败，请检查音频内容和格式") from exc


def save_artifacts(result, run_vc):
    run = ARTIFACT_ROOT / uuid.uuid4().hex
    audio = result["audio_wav_base64"]
    files = {"protected_output.wav": audio["adv_input"]}
    if run_vc:
        files.update({"cloned_before.wav": audio["before"], "cloned_after.wav": audio["after"]})
    files["diagnostic.png"] = result["plot_png_base64"]
    report = {k: v for k, v in result.items() if k not in ("audio_wav_base64", "plot_png_base64")}
    with artifact_lock:
        run.mkdir(mode=0o700)
        try:
            for name, data in files.items():
                (run / name).write_bytes(base64.b64decode(data, validate=True))
            (run / "metrics.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
            cleanup_runs()
        except Exception:
            shutil.rmtree(run, ignore_errors=True)
            raise
    return [
        {"kind": kind, "label": label, "filename": name,
         "url": f"/api/platform/artifacts/{run.name}/{name}"}
        for name, (kind, label) in ARTIFACTS.items()
        if name in files or name == "metrics.json"
    ]


@app.post("/api/platform/process")
def platform_process(
    protected_audio: UploadFile = File(...),
    content_audio: Optional[UploadFile] = File(None),
    alternate_audio: Optional[UploadFile] = File(None),
    method_id: Optional[str] = Form(None),
    parameters: str = Form("{}"),
):
    try:
        with artifact_lock:
            cleanup_runs()
        if method_id is not None and method_id != "rw_voiceshield":
            raise HTTPException(400, "method_id 应为 rw_voiceshield")
        options = parse_parameters(parameters)
        protected = platform_audio(protected_audio, "待保护音频")
        content = platform_audio(content_audio, "内容音频", "content.wav")
        alternate = platform_audio(alternate_audio, "替代音频", "alternate.wav")
        try:
            result = run_inference(
                protected_wav=protected, content_wav=content, alternate_wav=alternate, **options
            )
        except FileNotFoundError as exc:
            raise HTTPException(503, "模型权重缺失，请检查服务配置") from exc
        artifacts = save_artifacts(result, options["run_vc"])
        return {"message": "语音保护完成，请在 30 分钟内下载结果", "artifacts": artifacts}
    except HTTPException:
        raise
    except Exception:
        logging.exception("VoiceShield processing failed")
        return JSONResponse({"error": "语音处理失败，请检查服务日志"}, 500)


@app.get("/api/platform/artifacts/{run_id}/{filename}")
def platform_artifact(run_id: str, filename: str):
    try:
        with artifact_lock:
            cleanup_runs()
            if RUN_ID.fullmatch(run_id) and filename in ARTIFACTS:
                run = ARTIFACT_ROOT / run_id
                path = run / filename
                if not run.is_symlink() and not path.is_symlink() and path.is_file():
                    # Read before releasing the lock so eviction cannot interrupt a download.
                    return Response(
                        path.read_bytes(), media_type=mimetypes.guess_type(filename)[0],
                        headers={"Cache-Control": "no-store"},
                    )
    except OSError:
        logging.exception("VoiceShield artifact access failed")
        return JSONResponse({"error": "读取结果失败"}, 500)
    return JSONResponse({"error": "结果不存在或已过期"}, 404)


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


def main():
    parser = argparse.ArgumentParser(description="Start RW-VoiceShield Web Frontend")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    global service
    service = VoiceShieldService(None if args.device == "auto" else args.device)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
