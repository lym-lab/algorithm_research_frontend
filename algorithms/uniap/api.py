"""Local HTTP adapter for the course frontend. Run a single worker."""
from collections import OrderedDict
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from threading import Lock
import wave

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from uniap.demo import DemoEngine

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:[0-9]+)?",
    allow_methods=["GET", "POST", "HEAD"],
    allow_headers=["Content-Type", "Range"],
)
engine = DemoEngine(device="cpu")
inference = Lock()
results = OrderedDict()
result_lock = Lock()


def error(message, status=400):
    return JSONResponse({"error": message}, status_code=status)


@app.exception_handler(RequestValidationError)
async def missing_input(request, exc):
    return error("请提交一个 WAV 文件、方法 ID 和参数。")


@app.get("/health")
def health():
    ready = engine.model_path.is_file() and engine.alphabet_path.is_file() and len(engine.checkpoints) == 10
    return JSONResponse({"ready": ready, "checkpoints": list(engine.checkpoints)}, status_code=200 if ready else 503)


@app.get("/files/{key}/{name}")
def download(key: str, name: str):
    with result_lock:
        data = results.get(key, {}).get(name)
    if data is None:
        return error("结果已过期，请重新处理。", 404)
    mime = "audio/wav" if name.endswith(".wav") else "application/json"
    return Response(data, media_type=mime, headers={"Cache-Control": "no-store"})


@app.post("/process")
def process(audio: UploadFile = File(...), method_id: str = Form(...), parameters: str = Form(...)):
    if method_id != "uniap":
        return error("方法 ID 应为 uniap。")
    try:
        args = json.loads(parameters)
    except (ValueError, RecursionError):
        return error("参数须为 JSON 对象。")
    if not isinstance(args, dict) or set(args) - {"checkpoint", "reference"}:
        return error("只支持 checkpoint 和 reference 两个参数。")
    label = args.get("checkpoint")
    reference = args.get("reference", "")
    if not isinstance(label, str) or not isinstance(reference, str) or len(reference) > 1000:
        return error("请选择实验配置，参考文本最长 1000 字符。")
    if label not in engine.checkpoints:
        return error("所选配置不可用，请核对权重包的解压目录和检查点。")
    if not engine.model_path.is_file() or not engine.alphabet_path.is_file():
        return error("模型或字母表缺失，请按 README 安装权重。", 503)
    if audio.size is None or audio.size > 2 * 1024 * 1024:
        return error("请上传不超过 2 MB 的 WAV 文件。", 413)
    if not inference.acquire(blocking=False):
        return error("正在处理另一段语音，请稍后重试。", 429)
    try:
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "input.wav"
            source.write_bytes(audio.file.read())
            try:
                result = engine.run(source, label, reference, output_dir=folder)
            except (wave.Error, EOFError, OverflowError):
                return error("无法读取 WAV，请检查文件是否完整。")
            except ValueError as exc:
                if str(source) in str(exc):
                    return error("需要完整的 16 kHz 单声道 PCM16 WAV 文件。")
                return error(str(exc))
            report = dict(checkpoint=label, reference=reference.strip(), clean=result.clean_text,
                          protected=result.attacked_text, metrics=result.metrics)
            files = {
                "clean.wav": Path(result.clean_audio).read_bytes(),
                "protected.wav": Path(result.attacked_audio).read_bytes(),
                "report.json": json.dumps(report, ensure_ascii=False, indent=2).encode(),
            }
    finally:
        inference.release()

    key = secrets.token_hex(16)
    with result_lock:
        results[key] = files
        if len(results) > 8:
            results.popitem(last=False)
    message = f"信噪比 {result.metrics['SNR (dB)']} dB。"
    if reference.strip():
        message += (f"字符错误率 {result.metrics['基线 CER']:.2%} → {result.metrics['攻击后 CER']:.2%}，"
                    f"词错误率 {result.metrics['基线 WER']:.2%} → {result.metrics['攻击后 WER']:.2%}。")
    message += f"基线识别「{result.clean_text}」，扰动后识别「{result.attacked_text}」。"
    return {"message": message, "artifacts": [
        {"kind": kind, "filename": name, "label": title, "url": f"/files/{key}/{name}"}
        for name, kind, title in [
            ("clean.wav", "audio", "基线语音"),
            ("protected.wav", "audio", "扰动后语音"),
            ("report.json", "json", "识别文本与指标"),
        ]
    ]}
