"""Serve the course frontend and translate its multipart contract to XAttnMark."""
import argparse
import base64
from collections import OrderedDict
from email import policy
from email.message import Message
from email.parser import BytesParser
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import secrets
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

LIMIT = 2 * 1024 * 1024
BODY_LIMIT = LIMIT + 16384
TTL = 15 * 60
METHOD_ID = b"group_a048_xattnmark_audio"
ROUTE = "/api/xattnmark/process"
ARTIFACT = re.compile(r"/api/xattnmark/files/([a-f0-9]{32})/(output\.wav|report\.json)")
DEV_ORIGINS = {"http://127.0.0.1:5173", "http://localhost:5173"}
HTTP = build_opener(ProxyHandler({}))


class RequestProblem(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def read_form(content_type, body):
    header = Message()
    header["Content-Type"] = content_type
    boundary = header.get_boundary()
    if header.get_content_type() != "multipart/form-data" or not boundary or not re.fullmatch(
        r"[A-Za-z0-9'()+_,./:=?-]{1,70}", boundary
    ):
        raise RequestProblem(415, "请使用 multipart/form-data 上传 WAV。")
    raw = b"Content-Type: multipart/form-data; boundary=\"" + boundary.encode("ascii") + b"\"\r\n\r\n" + body
    message = BytesParser(policy=policy.default).parsebytes(raw)
    if not message.is_multipart() or message.defects:
        raise RequestProblem(400, "上传的数据不完整。")
    parts = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if (part.get_content_disposition() != "form-data" or part.is_multipart() or
                name not in {"input_file", "method_id", "parameters"} or name in parts or
                part.get("Content-Transfer-Encoding")):
            raise RequestProblem(400, "上传字段无效。")
        parts[name] = part.get_payload(decode=True)
    if parts.get("method_id") != METHOD_ID or not parts.get("input_file"):
        raise RequestProblem(400, "请选择 XAttnMark 方法并提供 WAV 文件。")
    if len(parts["input_file"]) > LIMIT:
        raise RequestProblem(413, "WAV 文件不能超过 2 MiB。")
    try:
        values = json.loads(parts.get("parameters", b"{}"))
    except (ValueError, RecursionError):
        raise RequestProblem(400, "算法参数需要合法的 JSON。")
    if not isinstance(values, dict) or values.keys() - {"mode", "message", "reduced_strength"}:
        raise RequestProblem(400, "算法参数无效。")
    mode = values.get("mode", "embed")
    number = values.get("message", 2026)
    if mode not in ("embed", "detect") or (mode == "embed" and (type(number) is not int or not 0 <= number <= 65535)):
        raise RequestProblem(400, "写入消息必须是 0–65535 的整数。")
    reduced_strength = values.get("reduced_strength", False)
    if type(reduced_strength) is not bool:
        raise RequestProblem(400, "降低水印强度须为布尔值。")
    return parts["input_file"], mode, number, 0.5 if reduced_strength else 1.0


class Results:
    def __init__(self):
        self.entries = OrderedDict()
        self.lock = threading.Lock()

    def purge(self, now):
        while self.entries and next(iter(self.entries.values()))[0] <= now:
            self.entries.popitem(last=False)

    def store(self, files):
        with self.lock:
            now = time.monotonic()
            self.purge(now)
            token = secrets.token_hex(16)
            self.entries[token] = (now + TTL, files)
            if len(self.entries) > 24:
                self.entries.popitem(last=False)
            return token

    def read(self, token, name):
        with self.lock:
            self.purge(time.monotonic())
            entry = self.entries.get(token)
            return entry[1].get(name) if entry else None


def infer(port, source, mode, number, strength):
    params = {"mode": mode}
    if mode == "embed":
        params.update(message=number, strength=strength)
    query = urlencode(params)
    request = Request(f"http://127.0.0.1:{port}/api/analyze?{query}", data=source, headers={"Content-Type": "audio/wav"})
    try:
        with HTTP.open(request, timeout=80) as response:
            return json.load(response)
    except HTTPError as exc:
        if exc.code in (400, 413, 415, 422):
            raise RequestProblem(exc.code, "需要 16 kHz、单声道、PCM16 WAV，时长 1–60 秒。")
        raise RequestProblem(502, "推理服务返回异常。")
    except (URLError, TimeoutError, ValueError):
        raise RequestProblem(503, "推理服务暂不可用，请确认 XAttnMark 模型服务已启动后重试。")


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=args[2].frontend, **kwargs)

    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def list_directory(self, path):
        self.send_error(HTTPStatus.NOT_FOUND)
        return None

    def end_headers(self):
        if getattr(self, "path", "").startswith("/api/xattnmark/"):
            self.send_header("Vary", "Origin")
            origin = self.headers.get("Origin")
            if origin in DEV_ORIGINS:
                self.send_header("Access-Control-Allow-Origin", origin)
        super().end_headers()

    def do_OPTIONS(self):
        path = urlsplit(self.path).path
        if path != ROUTE and not ARTIFACT.fullmatch(path):
            self.send_json(404, {"error": "算法接口不存在。"})
            return
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "POST" if path == ROUTE else "GET, HEAD")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def reply(self, status, body, mime, *, head=False):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def send_json(self, status, value):
        self.reply(status, json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        self.serve_path(head=False)

    def do_HEAD(self):
        self.serve_path(head=True)

    def serve_path(self, head):
        path = urlsplit(self.path).path
        if not path.startswith("/api/"):
            return super().do_HEAD() if head else super().do_GET()
        match = ARTIFACT.fullmatch(path)
        result = self.server.results.read(*match.groups()) if match else None
        if result is None:
            self.reply(404, b'{"error":"Result not found or expired."}', "application/json", head=head)
        else:
            mime, body = result
            self.reply(200, body, mime, head=head)

    def do_POST(self):
        if urlsplit(self.path).path != ROUTE:
            self.send_json(404, {"error": "算法接口不存在。"})
            return
        try:
            content_type = self.headers.get("Content-Type", "")
            if "\r" in content_type or "\n" in content_type:
                raise RequestProblem(400, "上传请求头无效。")
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if not 0 < length <= BODY_LIMIT:
                raise RequestProblem(413, "请选择不超过 2 MiB 的 WAV。")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise RequestProblem(400, "上传的数据不完整。")
            audio, mode, number, strength = read_form(content_type, raw)
            if not self.server.inference_slots.acquire(blocking=False):
                raise RequestProblem(503, "推理服务正在处理其他文件，请稍后重试。")
            try:
                result = infer(self.server.inference_port, audio, mode, number, strength)
            finally:
                self.server.inference_slots.release()
            report = result["report"]
            report.update(seconds=result["seconds"], waveforms=result["waveforms"])
            files = {"report.json": ("application/json; charset=utf-8",
                                    json.dumps(report, ensure_ascii=False, indent=2).encode())}
            if mode == "embed":
                files["output.wav"] = ("audio/wav", base64.b64decode(result["output_wav"], validate=True))
                summary = f"写入并回读成功，消息 {report['output']['message']}。" if report["verified"] else "已导出 WAV，写入消息未通过回读验证。"
            else:
                detection = report["input"]
                summary = f"检出水印，回读消息 {detection['message']}。" if detection["detected"] else "未检出水印。"
            token = self.server.results.store(files)
            artifacts = []
            for name, kind, label in (("output.wav", "audio", "带水印音频"), ("report.json", "json", "检测报告")):
                if name in files:
                    artifacts.append({"kind": kind, "label": label, "filename": name,
                                      "url": f"/api/xattnmark/files/{token}/{name}"})
        except RequestProblem as exc:
            self.send_json(exc.status, {"error": str(exc)})
            return
        except TimeoutError:
            self.send_json(408, {"error": "上传超时，请重试。"})
            return
        except (ValueError, TypeError, KeyError):
            self.send_json(502, {"error": "推理服务没有返回完整结果。"})
            return
        self.send_json(200, {"message": summary, "artifacts": artifacts})


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--inference-port", type=int, default=8787)
    args = parser.parse_args()
    if not (args.dist / "index.html").is_file():
        parser.error("Build the frontend first; --dist must contain index.html.")

    class Server(ThreadingHTTPServer):
        frontend = str(args.dist.resolve())
        inference_port = args.inference_port
        results = Results()
        inference_slots = threading.BoundedSemaphore(2)

    with Server(("127.0.0.1", args.port), Handler) as server:
        print(f"Course frontend: http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
