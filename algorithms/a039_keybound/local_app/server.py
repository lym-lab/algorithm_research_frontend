"""Small localhost-only HTTP server. Run: python local_app/server.py"""

from __future__ import annotations

import base64
import binascii
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from time import perf_counter

from engine import Engine, read_wav

HERE = Path(__file__).resolve().parent
MAX_BODY = 6_000_000
engine = Engine()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Request contents can include secret keys; never log request bodies.
        pass

    def send_bytes(self, status: int, data: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status: int, value: dict):
        self.send_bytes(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        routes = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                  "/style.css": ("style.css", "text/css; charset=utf-8")}
        if self.path not in routes:
            return self.send_json(404, {"error": "未找到页面"})
        filename, mime = routes[self.path]
        self.send_bytes(200, (HERE / filename).read_bytes(), mime)

    def do_POST(self):
        if self.path not in ("/api/embed", "/api/verify"):
            return self.send_json(404, {"error": "未知接口"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                raise ValueError("上传数据过大或为空，最长支持 120 秒")
            request = json.loads(self.rfile.read(size))
            audio = base64.b64decode(request["audio_base64"], validate=True)
            message, secret = request["message"], request["secret"]
            started = perf_counter()
            if self.path == "/api/embed":
                output = engine.embed(audio, message, secret)
                result = {"audio_base64": base64.b64encode(output).decode("ascii"),
                          "duration_seconds": round(len(read_wav(output)) / 16000, 3)}
            else:
                result = engine.verify(audio, message, secret)
            result["processing_seconds"] = round(perf_counter() - started, 3)
            self.send_json(200, result)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError, binascii.Error) as exc:
            self.send_json(400, {"error": str(exc) or "请求数据无效"})


if __name__ == "__main__":
    host, port = "127.0.0.1", 8765
    print(f"KeyBound 本地演示：http://{host}:{port}/", flush=True)
    HTTPServer((host, port), Handler).serve_forever()
