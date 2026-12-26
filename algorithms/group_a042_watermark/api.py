"""Local, single-worker HTTP adapter for group A042."""
import asyncio
import io
import json
import logging
import secrets
from pathlib import Path

import soundfile as sf
import torch
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from timecollapse import demo_service as demo
from timecollapse.config import ATTACKS
from timecollapse.origin import MAX_UPLOAD_BYTES, run_origin

METHOD = "group_a042_watermark"
ORIGINS = [f"http://{host}:{port}" for host in ("127.0.0.1", "localhost") for port in (5173, 4173)]
SPECS = json.loads((Path(__file__).resolve().parents[2] / "public" / "methods" /
                    f"{METHOD}.json").read_text(encoding="utf-8"))["parameters"]
DEFAULTS = {p["name"]: p["default"] for p in SPECS}
RESULTS = {}
BUSY = asyncio.Lock()
torch.set_num_threads(min(4, torch.get_num_threads()))


def parameters(raw):
    if not isinstance(raw, str):
        raise demo.DemoError("缺少 parameters 参数。")
    try:
        supplied = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise demo.DemoError("parameters 必须是 JSON 对象。") from exc
    if not isinstance(supplied, dict) or supplied.keys() - DEFAULTS.keys():
        raise demo.DemoError("请使用本方法配置中的参数。")
    values = DEFAULTS | supplied
    if values["task"] not in ("single", "multiplex", "origin"):
        raise demo.DemoError("实验任务无效。")
    if values["attack"] not in ("none", *ATTACKS):
        raise demo.DemoError("未知音频扰动。")
    if values["delay_ms"] not in ("80", "160", "320"):
        raise demo.DemoError("片头长度应为 80、160 或 320 毫秒。")
    if type(values["seed"]) is not int or not 0 <= values["seed"] < 2**32:
        raise demo.DemoError("随机种子须为 0 至 4294967295 的整数。")
    for key in ("message_a", "message_b"):
        word = values[key]
        if not isinstance(word, str) or len(word) != 16 or set(word) - {"0", "1"}:
            raise demo.DemoError("每条消息应为 16 个 0 或 1。")
    return values


def infer(raw, params):
    try:
        info = sf.info(io.BytesIO(raw))
    except (RuntimeError, ValueError, OSError) as exc:
        raise demo.DemoError("无法读取音频，请上传有效 WAV。") from exc
    if info.format not in ("WAV", "WAVEX", "RF64") or info.frames < 1:
        raise demo.DemoError("仅支持有采样数据的 WAV。")
    if info.channels > 2 or not 8000 <= info.samplerate <= 96000 or info.duration > 120:
        raise demo.DemoError("请选择单声道或双声道、8–96 kHz、最长 120 秒的 WAV。")
    task, seed = params["task"], params["seed"]
    if task == "origin":
        scenes = run_origin(raw, delay_ms=int(params["delay_ms"]), seed=seed)
        report = {"parameters": params, "conditions": scenes}
        def scores(scene):
            return " / ".join(str(v["correct_bits_out_of_32"]) for v in scenes[scene]["arms"].values())
        summary = (f"原点 / 盲移 / V2（共 32 位）：前插零 {scores('edit_zero')}；"
                   f"原停顿 {scores('native_pause')}；非零底噪 {scores('edit_floor')}。")
        files = []
    else:
        audio, meta = demo.prepare_audio(raw, "input.wav", task)
        words = [params["message_a"]]
        if task == "multiplex":
            words.append(params["message_b"])
        attack = params["attack"]
        request = {"task": task, "mode": "embed", "seed": seed, "messages": words,
                   "coverage": "full", "attack_names": [] if attack == "none" else [attack]}
        report = demo.run_demo(request, audio)
        report["audio_info"] = meta
        wavs = report.pop("audios")
        files = [("audio", "处理后音频", "processed.wav", wavs["attacked"])]
        if attack != "none":
            files.append(("audio", "仅嵌入水印（扰动前）", "watermarked.wav", wavs["watermarked"]))
        def bit_count(method):
            rows = report["messages"]
            if any(row[method] is None for row in rows):
                return "未完整检出"
            n = sum(a == b for row in rows for a, b in zip(row[method], row["truth"]))
            return f"{n}/{16 * len(rows)}"
        summary = (f"读对位数：原生 {bit_count('native')}，固定网格 {bit_count('grid')}，"
                   f"时序解码 {bit_count('learned')}。")
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2).encode()
    files.append(("json", "解码与对照结果", "result.json", data))
    return summary, files


def error(message, status=400):
    return JSONResponse({"error": message}, status_code=status)


async def process(request):
    if request.headers.get("origin") not in [None, *ORIGINS]:
        return error("请从本机课程前端访问。", 403)
    if BUSY.locked():
        return error("CPU 正在处理上一条音频，请稍后再试。", 429)
    async with BUSY:
        try:
            async with request.form(max_files=1, max_fields=2, max_part_size=8192) as form:
                if form.get("method_id") != METHOD:
                    return error("方法 ID 不匹配。")
                params = parameters(form.get("parameters"))
                upload = form.get("audio")
                if not isinstance(upload, UploadFile):
                    return error("请上传 audio 文件。")
                raw = await upload.read(MAX_UPLOAD_BYTES + 1)
                if len(raw) > MAX_UPLOAD_BYTES:
                    return error("WAV 不能超过 20 MiB。", 413)
            summary, files = await run_in_threadpool(infer, raw, params)
        except demo.DemoError as exc:
            return error(str(exc), 422)
        except HTTPException as exc:
            return error("请使用 multipart 表单提交一份音频和方法参数。", exc.status_code)
        except Exception:
            logging.getLogger(__name__).exception("A042 inference failed")
            return error("推理失败，请检查模型、音频及服务端日志。", 500)
        key = secrets.token_urlsafe(18)
        if len(RESULTS) >= 8:
            del RESULTS[next(iter(RESULTS))]
        RESULTS[key] = {name: data for _, _, name, data in files}
        asyncio.get_running_loop().call_later(900, RESULTS.pop, key, None)
        artifacts = [{"kind": kind, "label": label, "filename": name, "url": f"/files/{key}/{name}"}
                     for kind, label, name, _ in files]
        return JSONResponse({"message": summary, "artifacts": artifacts})


async def download(request):
    name = request.path_params["filename"]
    data = RESULTS.get(request.path_params["key"], {}).get(name)
    if data is None:
        return error("结果已过期或不存在，请重新处理。", 404)
    mime = "audio/wav" if name.endswith(".wav") else "application/json"
    return Response(data, media_type=mime, headers={"Cache-Control": "no-store"})


async def health(request):
    missing = sorted({f for task in demo.DURATIONS for f in demo.missing_models(task)})
    return JSONResponse({"method": METHOD, "missing_files": missing, "busy": BUSY.locked()},
                        status_code=503 if missing else 200)


app = CORSMiddleware(Starlette(routes=[
    Route("/process", process, methods=["POST"]),
    Route("/files/{key}/{filename}", download),
    Route("/health", health),
]), allow_origins=ORIGINS, allow_methods=["GET", "POST"])
