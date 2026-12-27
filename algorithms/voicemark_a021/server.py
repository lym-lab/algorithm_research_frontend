"""Local course-platform adapter. Run with the environment of VoiceMark-BitCS."""
import argparse
import base64
import json
import os
import re
import secrets
import sys
import threading
import time
from collections import OrderedDict
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
METHOD = HERE.name
MAX_AUDIO = 8 * 1024 * 1024
TTL = 900
ORIGINS = {f"http://{host}:{port}" for host in ("127.0.0.1", "localhost")
           for port in (5173, 4173)}
RESULTS = OrderedDict()
CACHE_LOCK = threading.Lock()
BUSY = threading.Lock()


def prune():
    now = time.monotonic()
    while RESULTS and next(iter(RESULTS.values()))[0] <= now:
        RESULTS.popitem(last=False)


def publish(result, expected, bank):
    audio = result.pop("wav_base64", None)
    text = f"读出 {result['bits'] or '无编号'}"
    if result["correct"] is not None:
        text += f" | 与给定编号一致 {result['correct']}/16 位"
    score = result["score"]
    if score is not None:
        text += f" | 检测分数 {score:.4f}"
    row = result["registry_row"]
    if bank:
        text += f" | 登记表第 {row} 行唯一匹配" if row else " | 未唯一匹配，需复核"
    else:
        text += " | 未核验登记表，读数本身不能证明来源"
    report = dict(result, method_id=METHOD, expected=expected or None,
                  registry_size=len(bank), rule="score >= 0.01 and unique exact match" if bank else None)
    files = {}
    if audio is not None:
        files["marked.wav"] = ("audio/wav", base64.b64decode(audio, validate=True), "水印语音")
    files["report.json"] = ("application/json", json.dumps(report, ensure_ascii=False,
                            indent=2, allow_nan=False).encode(), "本次水印检测报告")
    key = secrets.token_urlsafe(24)
    with CACHE_LOCK:
        prune()
        while len(RESULTS) >= 32:
            RESULTS.popitem(last=False)
        RESULTS[key] = (time.monotonic() + TTL, files)
    return dict(message=text, artifacts=[
        dict(kind="audio" if mime == "audio/wav" else "json", label=label,
             filename=name, url=f"files/{key}/{name}")
        for name, (mime, _, label) in files.items()
    ])


def parse_form(content_type, body):
    if not content_type or "\n" in content_type or "\r" in content_type:
        raise ValueError("请用表单上传 WAV")
    header = ("Content-Type: " + content_type + "\r\nMIME-Version: 1.0\r\n\r\n").encode("latin1")
    message = BytesParser(policy=policy.default).parsebytes(header + body)
    if message.get_content_type() != "multipart/form-data" or message.defects or not message.is_multipart():
        raise ValueError("需要 multipart/form-data 表单")
    fields = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if (name not in ("audio", "parameters", "method_id") or name in fields or
                part.get_content_disposition() != "form-data" or part.is_multipart() or
                part.get("Content-Transfer-Encoding")):
            raise ValueError("请检查表单字段，不能重复上传")
        fields[name] = part.get_payload(decode=True)
    if fields.get("method_id") != METHOD.encode() or not fields.get("audio"):
        raise ValueError("缺少 WAV 或方法编号有误")
    if len(fields["audio"]) > MAX_AUDIO:
        raise OverflowError
    try:
        params = json.loads(fields.get("parameters", b"").decode("utf8"))
    except (ValueError, RecursionError):
        raise ValueError("参数必须是 JSON 对象") from None
    if not isinstance(params, dict) or set(params) - {"action", "bits", "registry"}:
        raise ValueError("请检查操作、编号和登记表")
    action = params.get("action")
    bits = params.get("bits", "")
    registry = params.get("registry", "")
    if not all(isinstance(v, str) for v in (action, bits, registry)) or action not in ("embed", "detect"):
        raise ValueError("请选择写入或检测，编号和登记表均使用文本")
    if (action == "embed" or bits) and not re.fullmatch("[01]{16}", bits):
        raise ValueError("编号必须是恰好 16 个 0 或 1。仅检测时可以留空")
    bank = registry.split()
    if len(registry) > 2000 or len(bank) > 100 or any(not re.fullmatch("[01]{16}", v) for v in bank):
        raise ValueError("登记表最多 100 个 16 位编号，用空格或换行隔开")
    return fields["audio"], action, bits, bank


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Do not persist filenames, result tokens or parameters.

    def allowed(self):
        origin = self.headers.get("Origin")
        port = self.server.server_port
        return (origin is None or origin in ORIGINS) and self.headers.get("Host") in {
            f"127.0.0.1:{port}", f"localhost:{port}"}

    def respond(self, status, data, mime="application/json", extra=None):
        if isinstance(data, dict):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        origin = self.headers.get("Origin")
        if origin in ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Range")
        self.send_header("Content-Type", mime)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def do_OPTIONS(self):
        self.respond(204 if self.allowed() else 403, b"")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self.allowed():
            return self.respond(403, {"error":"请从本机课程前端访问"})
        path = urlsplit(self.path).path
        if path == "/health":
            return self.respond(200, {"status":"ok", "method_id":METHOD, "busy":BUSY.locked()})
        parts = path.split("/")
        record = None
        if len(parts) == 4 and parts[1] == "files":
            with CACHE_LOCK:
                prune()
                record = RESULTS.get(parts[2], (0, {}))[1].get(parts[3])
        if not record:
            return self.respond(404, {"error":"结果不存在或已过期，请重新运行"})
        mime, data, _ = record
        total = len(data)
        headers = {"Accept-Ranges":"bytes"}
        interval = self.headers.get("Range")
        if interval:
            m = re.fullmatch(r"bytes=([0-9]{1,12})-([0-9]{0,12})", interval)
            if m:
                start = int(m[1])
                end = min(int(m[2] or total-1), total-1)
                if start <= end:
                    headers["Content-Range"] = f"bytes {start}-{end}/{total}"
                    return self.respond(206, data[start:end+1], mime, headers)
            return self.respond(416, b"", mime, {"Content-Range":f"bytes */{total}"})
        self.respond(200, data, mime, headers)

    def do_POST(self):
        if not self.allowed():
            return self.respond(403, {"error":"请使用 127.0.0.1 的 5173 或 4173 端口"})
        if self.path != "/process":
            return self.respond(404, {"error":"请使用 /process"})
        if not BUSY.acquire(blocking=False):
            return self.respond(429, {"error":"正在处理另一段音频，请稍后重试"})
        try:
            self.connection.settimeout(45)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_AUDIO + 65536:
                raise OverflowError
            raw, action, bits, bank = parse_form(self.headers.get("Content-Type"), self.rfile.read(length))
            result = self.server.infer(raw, "VoiceMark", action, bits, bank)
            self.respond(200, publish(result, bits, bank))
        except (ConnectionError, TimeoutError):
            return
        except OverflowError:
            self.respond(413, {"error":"缺少音频或超过 8 MiB"})
        except ValueError as err:
            self.respond(400, {"error":str(err)[:200]})
        except Exception as err:
            print("Inference failed:", type(err).__name__, file=sys.stderr, flush=True)
            self.respond(503, {"error":"处理失败，请确认模型环境和权重后重试"})
        finally:
            BUSY.release()


class Server(ThreadingHTTPServer):
    def service_actions(self):
        with CACHE_LOCK:
            prune()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=HERE.parents[2] / "VoiceMark-BitCS")
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    code = args.project.resolve() / "code"
    if not (code / "live.py").is_file():
        parser.error("找不到 VoiceMark 源码，请用 --project 指向包含 code 的项目根目录")
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="3", MKL_NUM_THREADS="3")
    sys.path.insert(0, str(code))
    import live
    live.ASSETS = args.assets.resolve() if args.assets else code / "assets"
    live.THREADS = 3
    live.get_engine("VoiceMark")  # verifies pinned files and loads the real CPU model
    with Server(("127.0.0.1", args.port), Handler) as srv:
        srv.infer = live.process
        print(f"VoiceMark ready at http://127.0.0.1:{srv.server_port}/process", flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    main()
