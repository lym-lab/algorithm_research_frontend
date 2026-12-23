"""Local SS-TD experiment for the course frontend. Run with one worker."""
import asyncio
import json
import secrets
from io import BytesIO

import numpy as np
import soundfile as sf
from PIL import Image
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from src.embedding import embed_watermark
from src.extraction import extract_watermark
from src.gain_compensation import compensate_gain, rms
from src.metrics import ber, nc, pixel_accuracy, snr

RATE = 44100
MB = 1024 ** 2
ORIGINS = [f"http://{host}:{port}" for host in ("localhost", "127.0.0.1")
           for port in (5173, 4173)]
results = {}
busy = asyncio.Lock()


def encode_audio(samples):
    buf = BytesIO()
    sf.write(buf, samples, RATE, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.getvalue(), sf.read(buf)[0]


def experiment(audio, picture, params):
    if not isinstance(params, dict) or set(params) != {"alpha", "gain"}:
        raise ValueError("需要 alpha 和 gain 两个参数")
    alpha, gain = params["alpha"], params["gain"]
    for v, low, high in [(alpha, 0.01, 1), (gain, 0.25, 1.5)]:
        if type(v) not in (int, float) or not low <= v <= high:
            raise ValueError("请检查嵌入强度和增益范围")
    with sf.SoundFile(BytesIO(audio)) as f:
        if f.format not in ("WAV", "WAVEX") or f.samplerate != RATE or f.channels != 1:
            raise ValueError("请使用 44100 Hz 单声道 WAV")
        if not RATE <= len(f) <= RATE * 15:
            raise ValueError("仅支持 1 至 15 秒的音频")
        x = f.read()
    if not np.isfinite(x).all() or not 1e-8 < np.max(np.abs(x)) <= 1:
        raise ValueError("请检查静音、非有限值或超幅音频")
    with Image.open(BytesIO(picture), formats=["PNG"]) as img:
        if img.size != (64, 64):
            raise ValueError("请上传 64 × 64 的 PNG 图片")
        wm = np.array(img.convert("L"))

    y, meta = embed_watermark(x, wm, alpha=alpha, k=2, n=4, seed=42)
    marked, received = encode_audio(y)
    scaled = received * gain
    attacked, observed = encode_audio(scaled)
    corrected, estimate = compensate_gain(observed, rms(received))
    files = {"marked.wav": ("带水印音频", marked), "scaled.wav": ("调整增益后", attacked)}
    report = {"parameters": params, "estimated_gain": estimate,
              "clipped_samples": int(((scaled < -1) | (scaled > 32767 / 32768)).sum())}
    score = snr(x, received)
    report["snr_db"] = score if np.isfinite(score) else str(score)
    for name, label, signal in [("baseline", "未调音量", received),
                                ("direct", "直接提取", observed),
                                ("corrected", "RMS 补偿后", corrected)]:
        recovered, details = extract_watermark(signal, meta, selected_indices=[1, 2],
                                                return_details=True)
        buf = BytesIO()
        Image.fromarray(recovered).save(buf, format="PNG")
        accuracy = pixel_accuracy(wm, recovered)
        corr = nc(wm, recovered)
        report[name] = {"ber": ber(wm, recovered), "nc": corr if np.isfinite(corr) else None,
                        "pixel_accuracy": accuracy, "invalid": details["invalid_pixel_count"]}
        files[name + ".png"] = (f"{label}（像素准确率 {accuracy:.2%}）", buf.getvalue())
    files["metrics.json"] = ("实验指标", json.dumps(report, indent=2, allow_nan=False).encode())
    return files


def error(message, status=400):
    return JSONResponse({"error": message}, status_code=status)


async def process(request):
    if request.headers.get("origin") not in [None, *ORIGINS]:
        return error("前端来源不在允许范围内", 403)
    size = request.headers.get("content-length", "")
    if not size.isdigit() or int(size) > 5 * MB:
        return error("需要标明长度，整个请求不得超过 5 MiB", 413)
    if busy.locked():
        return error("正在处理其他请求，请稍后重试", 429)
    async with busy:
        try:
            async with request.form(max_files=2, max_fields=2, max_part_size=8192) as data:
                if data.get("method_id") != "group_n025_sstd":
                    return error("方法 ID 不匹配")
                params = json.loads(data["parameters"])
                audio = await data["audio"].read()
                picture = await data["watermark"].read()
                if len(audio) > 3 * MB or len(picture) > MB:
                    return error("音频上限 3 MiB，图像上限 1 MiB", 413)
        except Exception:
            return error("请提交 WAV、PNG 和有效的 JSON 参数")
        try:
            files = await run_in_threadpool(experiment, audio, picture, params)
        except ValueError as exc:
            return error(str(exc))
        except (OSError, RuntimeError, Image.DecompressionBombError):
            return error("文件解码失败，请检查 WAV 和 PNG 是否有效")
        except Exception:
            return error("计算失败，请检查输入并重试", 500)

    token = secrets.token_hex(16)
    if len(results) >= 8:
        results.pop(next(iter(results)))
    results[token] = files
    asyncio.get_running_loop().call_later(900, results.pop, token, None)
    artifacts = [{"filename": name, "label": label, "url": f"/files/{token}/{name}",
                  "kind": {"wav": "audio", "png": "image", "json": "json"}[name.split(".")[-1]]}
                 for name, (label, _) in files.items()]
    return JSONResponse({"message": "已完成嵌入和提取对照，请及时下载结果", "artifacts": artifacts})


async def download(request):
    name = request.path_params["name"]
    item = results.get(request.path_params["token"], {}).get(name)
    if not item:
        return error("结果已过期，请重新运行", 404)
    mime = {"wav": "audio/wav", "png": "image/png", "json": "application/json"}
    return Response(item[1], media_type=mime[name.split(".")[-1]], headers={"Cache-Control": "no-store"})


app = CORSMiddleware(Starlette(routes=[
    Route("/process", process, methods=["POST"]),
    Route("/files/{token}/{name}", download)
]), allow_origins=ORIGINS, allow_methods=["POST", "GET"])

