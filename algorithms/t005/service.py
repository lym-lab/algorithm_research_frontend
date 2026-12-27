import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from uuid import uuid4

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from cmw import Inference
from media import MAX_MIB, process

app = FastAPI(title="跨模态水印")
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)
model = Inference(device=os.environ.get("T005_DEVICE", "cpu"))
busy = Lock()
storage = Lock()
results = {}
types = {
    "video": "video/mp4",
    "audio": "audio/wav",
    "image": "image/png",
    "json": "application/json",
}


def error(message, status=422):
    return JSONResponse({"error": message}, status_code=status)


@app.exception_handler(RequestValidationError)
async def invalid_request(request, exc):
    return error("请提交 input_file、method_id 和 parameters。")


@app.get("/health")
def health():
    return {
        "ready": True,
        "weights": model.digest,
        "methods": ["t005_embed", "t005_recover"],
    }


def expire():
    for key, (deadline, _) in list(results.items()):
        if deadline <= monotonic():
            del results[key]


@app.get("/files/{job}/{name}")
def download(job: str, name: str):
    with storage:
        expire()
        item = results.get(job, (None, {}))[1].get(name)
    if not item:
        return error("结果已过期或不存在。", 404)
    content, mime = item
    return Response(content, media_type=mime, headers={"Cache-Control": "no-store"})


@app.post("/api/process")
def run(
    request: Request,
    input_file: UploadFile = File(...),
    method_id: str = Form(...),
    parameters: str = Form(...),
):
    if method_id not in ("t005_embed", "t005_recover"):
        return error("未知方法。")
    if not (input_file.filename or "").lower().endswith(".mp4"):
        return error("仅支持 MP4。")
    try:
        args = json.loads(parameters)
    except ValueError:
        return error("参数应为 JSON 对象。")
    allowed = {"codec"} if method_id == "t005_embed" else set()
    if (
        not isinstance(args, dict)
        or set(args) - allowed
        or args.get("codec", "web") not in ("web", "rgb")
    ):
        return error("嵌入仅支持 web 或 rgb 编码，恢复不需要参数。")
    if method_id == "t005_embed":
        args.setdefault("codec", "web")
    if not busy.acquire(blocking=False):
        return error("正在处理另一段视频，请稍后重试。", 429)
    try:
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "input.mp4"
            data = input_file.file.read(MAX_MIB * 1024**2 + 1)
            if len(data) > MAX_MIB * 1024**2:
                return error("视频不能超过 24 MiB。", 413)
            path.write_bytes(data)
            items = process(model, path, folder, method_id, args)
            files = {
                name: ((folder / name).read_bytes(), types[kind])
                for kind, _, name in items
            }
        job = uuid4().hex
        with storage:
            expire()
            while len(results) >= 4:
                del results[next(iter(results))]
            results[job] = monotonic() + 1800, files
        return {
            "artifacts": [
                {
                    "kind": kind,
                    "label": label,
                    "filename": name,
                    "url": f"{request.scope.get('root_path', '')}/files/{job}/{name}",
                }
                for kind, label, name in items
            ],
            "message": "处理完成。结果最多保留最近四次，下载链接有效期 30 分钟。",
        }
    except ValueError as exc:
        return error(str(exc))
    except subprocess.SubprocessError:
        return error("音视频解码或编码失败，请检查输入文件与 FFmpeg。")
    except (OSError, RuntimeError):
        return error("本地处理失败，请检查 FFmpeg、模型和可用内存。", 500)
    finally:
        busy.release()
