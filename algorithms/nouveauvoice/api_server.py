from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import gradio as gr
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile

from app import build_app, service as get_service


PROJECT_ROOT = Path(__file__).resolve().parent
API_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "api"
API_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METHOD_ID = "nouveauvoice"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MIN_STRENGTH = 1
MAX_STRENGTH = 8
DEFAULT_STRENGTH = 6
DEFAULT_SEED = 42
MAX_SEED = 2147483647

PUBLIC_BASE_URL = os.environ.get(
    "PUBLIC_BASE_URL", "http://1.94.209.3:7862"
).rstrip("/")

_INFERENCE_LOCK = asyncio.Lock()


def _error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


def _parse_parameters(raw: Any) -> tuple[int, int]:
    if raw is None or raw == "":
        payload: dict[str, Any] = {}
    elif isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("parameters 必须是合法的 JSON 字符串。") from exc
    elif isinstance(raw, dict):
        payload = raw
    else:
        raise ValueError("parameters 必须是 JSON 对象。")

    if not isinstance(payload, dict):
        raise ValueError("parameters 必须是 JSON 对象。")

    strength = payload.get("strength", DEFAULT_STRENGTH)
    seed = payload.get("seed", DEFAULT_SEED)

    if isinstance(strength, bool) or not isinstance(strength, int):
        raise ValueError("strength 必须是 1 到 8 的整数。")
    if not MIN_STRENGTH <= strength <= MAX_STRENGTH:
        raise ValueError("strength 必须在 1 到 8 之间。")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed 必须是 0 到 2147483647 的整数。")
    if not 0 <= seed <= MAX_SEED:
        raise ValueError("seed 必须在 0 到 2147483647 之间。")

    return strength, seed


def _run_generation(
    source_path: Path, strength: int, seed: int
) -> tuple[str, dict[str, Any]]:
    return get_service().generate_anonymized_audio(
        source_path,
        strength=strength,
        seed=seed,
    )


def build_server() -> FastAPI:
    api = FastAPI(
        title="NouveauVoice Algorithm API",
        version="1.0.0",
        description="NouveauVoice 语音匿名化课程项目 HTTP 接口",
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @api.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "NouveauVoice",
            "method_id": METHOD_ID,
            "version": "1.0.0",
        }

    @api.post("/process")
    async def process(request: Request) -> JSONResponse:
        started = time.time()
        try:
            form = await request.form()
        except Exception:
            return _error(400, "请求必须是 multipart/form-data 格式。")

        method_id = form.get("method_id")
        if method_id != METHOD_ID:
            return _error(
                400,
                f"method_id 不匹配，当前服务只支持 {METHOD_ID}。",
            )

        try:
            strength, seed = _parse_parameters(form.get("parameters"))
        except ValueError as exc:
            return _error(422, str(exc))

        audio = form.get("audio")
        if not isinstance(audio, UploadFile):
            return _error(400, "缺少音频文件字段 audio。")

        original_name = (audio.filename or "").strip()
        if Path(original_name).suffix.lower() != ".wav":
            return _error(415, "当前接口只支持 WAV 音频。")

        payload_bytes = await audio.read()
        if not payload_bytes:
            return _error(400, "上传的音频文件为空。")
        if len(payload_bytes) > MAX_UPLOAD_BYTES:
            return _error(413, "音频文件不能超过 20 MB。")

        temp_dir = Path(tempfile.mkdtemp(prefix="nouveauvoice_api_"))
        source_path = temp_dir / "input.wav"
        source_path.write_bytes(payload_bytes)

        try:
            async with _INFERENCE_LOCK:
                output_path, metrics = await asyncio.to_thread(
                    _run_generation,
                    source_path,
                    strength,
                    seed,
                )

            job_id = uuid.uuid4().hex[:12]
            audio_name = f"nouveauvoice_{job_id}.wav"
            report_name = f"nouveauvoice_{job_id}.json"
            shutil.copyfile(output_path, API_OUTPUT_DIR / audio_name)

            report = dict(metrics)
            report["method_id"] = METHOD_ID
            report["request_elapsed_seconds"] = round(time.time() - started, 3)
            (API_OUTPUT_DIR / report_name).write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            audio_url = f"{PUBLIC_BASE_URL}/files/{audio_name}"
            report_url = f"{PUBLIC_BASE_URL}/files/{report_name}"
            return JSONResponse(
                status_code=200,
                content={
                    "message": (
                        f"匿名语音生成完成：强度 N={strength}，随机种子 {seed}。"
                    ),
                    "artifacts": [
                        {
                            "kind": "audio",
                            "label": "匿名输出语音",
                            "filename": (
                                f"anonymized_N{strength}_seed{seed}.wav"
                            ),
                            "url": audio_url,
                        },
                        {
                            "kind": "json",
                            "label": "本次运行指标",
                            "filename": (
                                f"metrics_N{strength}_seed{seed}.json"
                            ),
                            "url": report_url,
                        },
                    ],
                },
            )
        except ValueError as exc:
            return _error(422, str(exc))
        except Exception as exc:
            return _error(500, f"算法处理失败：{exc}")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    api.mount(
        "/files",
        StaticFiles(directory=str(API_OUTPUT_DIR)),
        name="files",
    )

    demo = build_app()
    return gr.mount_gradio_app(
        api,
        demo,
        path="/",
        show_error=True,
    )


application = build_server()


if __name__ == "__main__":
    uvicorn.run(
        application,
        host=os.environ.get("APP_HOST", "0.0.0.0"),
        port=int(os.environ.get("APP_PORT", "7862")),
        log_level="info",
    )
