"""HTTP adapter for the algorithm research platform.

The platform sends multipart/form-data to POST /process with fields:
  audio, method_id, parameters (JSON string)

Run this service on the same host as the model. Put it behind an HTTPS reverse
proxy before publishing the endpoint in public/methods/*.json.
"""
from __future__ import annotations

import io
import json
import tempfile
import threading
import re
from collections import OrderedDict

import soundfile as sf
import os
import subprocess
import sys
import time
import uuid
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(os.environ.get("VQANON_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
CHECKPOINT = Path(os.environ.get("VQANON_CHECKPOINT", ROOT / "weights" / "model.pt")).resolve()
POOL = Path(os.environ.get("VQANON_POOL", ROOT / "weights" / "speaker_pool.pt")).resolve()
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "").rstrip("/")
PORT = int(os.environ.get("PORT", "8780"))
MAX_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 30
METHOD = "a086_speaker_anonymization"
BUSY = threading.Lock()
CACHE_LOCK = threading.Lock()
RESULTS: OrderedDict[str, tuple[float, bytes]] = OrderedDict()
TTL = 1800
MAX_RESULTS = 32


def expire():
    now = time.monotonic()
    with CACHE_LOCK:
        while RESULTS and next(iter(RESULTS.values()))[0] <= now:
            RESULTS.popitem(last=False)


def clean_loop():
    while True:
        time.sleep(30)
        expire()


def infer(body, content_type):
    fields = parse_multipart(content_type, body)
    if fields.get("method_id", (None, None))[1] != METHOD.encode():
        raise ValueError("方法 ID 与接口不匹配。")
    filename, audio = fields.get("audio", ("", b""))
    suffix = Path(filename).suffix.lower()
    if suffix not in {".wav", ".flac"} or not audio or len(audio) > MAX_BYTES:
        raise ValueError("请上传不超过 25 MiB 的 WAV 或 FLAC 文件。")
    try:
        info = sf.info(io.BytesIO(audio))
    except (RuntimeError, ValueError, TypeError) as exc:
        raise ValueError("音频无法解码，请检查文件。") from exc
    if info.format not in {"WAV", "WAVEX", "FLAC", "RF64"} or not 0.25 <= info.duration <= MAX_SECONDS:
        raise ValueError("请选择 0.25 到 30 秒的 WAV 或 FLAC。")
    if info.channels not in (1, 2) or not 8000 <= info.samplerate <= 192000:
        raise ValueError("仅支持 8 到 192 kHz 的单声道或双声道音频。")
    raw = fields.get("parameters", ("", b"{}"))[1]
    if len(raw) > 4096:
        raise ValueError("参数过长。")
    params = json.loads(raw.decode("utf-8"))
    if not isinstance(params, dict) or set(params) - {"f0_strategy", "seed", "source_speaker"}:
        raise ValueError("参数应为包含已知字段的 JSON 对象。")
    strategy = params.get("f0_strategy", "random")
    seed = params.get("seed", 42)
    speaker = params.get("source_speaker", "")
    if strategy not in ("original", "random", "target_mean"):
        raise ValueError("请选择有效的音高策略。")
    if type(seed) is not int or not 0 <= seed <= 2147483647:
        raise ValueError("种子必须是 0 到 2147483647 之间的整数。")
    if not isinstance(speaker, str) or len(speaker) > 120 or (speaker and not speaker.isprintable()):
        raise ValueError("说话人标签最多 120 个可打印字符。")
    with tempfile.TemporaryDirectory(prefix="a086-") as tmp:
        source = Path(tmp) / ("input" + suffix)
        output = Path(tmp) / "output.wav"
        source.write_bytes(audio)
        cmd = [sys.executable, "-m", "vqanon.cli", "infer", "--input", str(source),
               "--checkpoint", str(CHECKPOINT), "--pool", str(POOL), "--f0-strategy", strategy,
               "--seed", str(seed), "--max-seconds", str(MAX_SECONDS), "--device", "auto",
               "--output", str(output)]
        if speaker.strip():
            cmd.append("--source-speaker=" + speaker.strip())
        subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=180, check=True)
        return output.read_bytes()


def json_bytes(value: dict) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")


def parse_multipart(content_type: str, body: bytes) -> dict[str, tuple[str, bytes]]:
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + body
    )
    if not message.is_multipart():
        raise ValueError("请求必须是 multipart/form-data。")
    fields: dict[str, tuple[str, bytes]] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name:
            fields[name] = (part.get_filename() or "", part.get_payload(decode=True) or b"")
    return fields


def cors(handler: BaseHTTPRequestHandler) -> None:
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type")


class Handler(BaseHTTPRequestHandler):
    server_version = "A086SpeakerAnonymization/1.0"

    def log_message(self, fmt: str, *args) -> None:
        pass  # Avoid logging download URLs.

    def send_json(self, status: int, payload: dict) -> None:
        data = json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        cors(self)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        cors(self)
        self.end_headers()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/health":
            ready = CHECKPOINT.is_file() and POOL.is_file()
            return self.send_json(200 if ready else 503, {"ready": ready, "method_id": METHOD})
        match = re.fullmatch(r"/files/([0-9a-f]{32})/output[.]wav", path)
        expire()
        with CACHE_LOCK:
            result = RESULTS.get(match[1]) if match else None
        if result is None:
            return self.send_json(404, {"error": "结果不存在或已过期，请重新处理。"})
        data = result[1]
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", 'inline; filename="anonymous.wav"')
        self.send_header("Cache-Control", "no-store")
        cors(self)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_POST(self):
        if urlsplit(self.path).path != "/process":
            return self.send_json(404, {"error": "无此接口。"})
        if not BUSY.acquire(blocking=False):
            return self.send_json(429, {"error": "服务器正在处理上一段音频，请稍后重试。"})
        try:
            self.connection.settimeout(60)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BYTES + 1024 * 1024:
                raise ValueError("上传为空或超过大小限制。")
            content_type = self.headers.get("Content-Type", "")
            if not content_type.lower().startswith("multipart/form-data;"):
                raise ValueError("请求必须使用 multipart/form-data。")
            output = infer(self.rfile.read(length), content_type)
            key = uuid.uuid4().hex
            expire()
            with CACHE_LOCK:
                if len(RESULTS) >= MAX_RESULTS:
                    RESULTS.popitem(last=False)
                RESULTS[key] = (time.monotonic() + TTL, output)
            self.send_json(200, {
                "message": "处理完成，请及时下载。结果最多保留 30 分钟。",
                "artifacts": [{"kind": "audio", "label": "匿名语音", "filename": "anonymous.wav",
                               "url": f"{PUBLIC_BASE_URL}/files/{key}/output.wav"}],
            })
        except (UnicodeError, json.JSONDecodeError, RecursionError):
            self.send_json(400, {"error": "请检查参数 JSON 和字符编码。"})
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
        except (subprocess.TimeoutExpired, TimeoutError):
            self.send_json(504, {"error": "处理超时，请换用更短的音频。"})
        except subprocess.CalledProcessError:
            self.send_json(422, {"error": "未能生成语音，请换一段清晰、非静音的录音。"})
        except Exception:
            self.send_json(500, {"error": "推理服务异常，请稍后重试。"})
        finally:
            BUSY.release()


if __name__ == "__main__":
    threading.Thread(target=clean_loop, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
