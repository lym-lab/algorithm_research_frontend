"""Course-compatible synchronous HTTP interface, Python standard library + NumPy."""

from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
import uuid
import wave

import numpy as np

from crop_extract import m_sequence, recover
from watermark import chaotic_mask, embed, read_bits, read_wav, write_bits, write_wav


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
LOCK = threading.Lock()
METHOD_ID = "a076_audio_watermark"
MAX_BODY = 24 * 1024 * 1024
UPLOAD_TIMEOUT_SECONDS = 30
PUBLIC_BASE = os.environ.get("PUBLIC_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def process(folder, parameters, uploads):
    operation = parameters.get("operation", "extract")
    original = read_wav(uploads["original"])
    if len(original) > 120 * 44100:
        raise ValueError("本服务最多处理 120 秒原始音频")
    if operation == "embed":
        bits = read_bits(uploads["watermark"])
        marked = embed(original, bits)
        write_wav(folder / "marked.wav", marked)
        key = bits ^ chaotic_mask() ^ m_sequence(np.ones(13, dtype=np.uint8))
        write_bits(folder / "key.txt", key)
        return [("audio", "带水印音频", "marked.wav"), ("text", "配套水印密钥", "key.txt")], {
            "operation": operation, "implementation": "simplified_phase2",
            "sample_rate": 44100, "watermark_bits": len(bits),
        }
    if operation != "extract":
        raise ValueError("operation 必须是 embed 或 extract")
    attacked = read_wav(uploads["attacked"])
    if len(attacked) > len(original):
        raise ValueError("待提取音频长度不能超过原始音频")
    key = read_bits(uploads["key"])
    bits, matches, count = recover(original, attacked, key)
    write_bits(folder / "recovered.txt", bits)
    report = {"operation": operation, "implementation": "simplified_phase2",
              "matched_segments": len(matches), "extracted_bits": count,
              "restored_bits": len(bits), "matches": matches}
    if "watermark" in uploads:
        expected = read_bits(uploads["watermark"])
        errors = int(np.count_nonzero(bits != expected))
        report.update(errors=errors, ber=errors / len(bits))
    return [("text", "恢复后的水印", "recovered.txt")], report


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, data, content_type="application/json; charset=utf-8"):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8") if isinstance(data, dict) else data
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self.respond(200, {"status": "ok", "method_id": METHOD_ID})
            return
        parts = self.path.split("/")
        if len(parts) == 4 and parts[1] == "files":
            task, filename = parts[2:]
            if len(task) == 32 and all(c in "0123456789abcdef" for c in task):
                allowed = {"marked.wav": "audio/wav", "key.txt": "text/plain",
                           "recovered.txt": "text/plain", "report.json": "application/json"}
                path = RESULTS / task / filename
                if filename in allowed and path.is_file():
                    self.respond(200, path.read_bytes(), allowed[filename])
                    return
        self.respond(404, {"error": "文件或接口不存在"})

    def do_POST(self):
        if self.path != "/process":
            self.respond(404, {"error": "接口不存在"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.respond(400, {"error": "Content-Length 格式错误"})
            return
        if not 0 < size <= MAX_BODY:
            self.respond(413, {"error": "上传总大小需在 24 MB 以内"})
            return
        content_type = self.headers.get("Content-Type", "")
        if not content_type.lower().startswith("multipart/form-data"):
            self.respond(400, {"error": "需要 multipart/form-data"})
            return
        if not LOCK.acquire(blocking=False):
            self.respond(503, {"error": "算法正在处理另一请求，请稍后重试"})
            return
        folder = None
        owns_lock = True
        try:
            self.connection.settimeout(UPLOAD_TIMEOUT_SECONDS)
            raw = self.rfile.read(size)
            self.connection.settimeout(None)
            if len(raw) != size:
                raise ValueError("上传未完成，请重新上传")
            message = BytesParser(policy=policy.default).parsebytes(
                ("Content-Type: " + content_type + "\r\nMIME-Version: 1.0\r\n\r\n").encode("ascii") + raw
            )
            if not message.is_multipart():
                raise ValueError("multipart 请求缺少有效 boundary")
            fields, files = {}, {}
            for part in message.iter_parts():
                name = part.get_param("name", header="content-disposition")
                if name in fields or name in files:
                    raise ValueError("请求字段重复")
                payload = part.get_payload(decode=True)
                if part.get_filename() is not None:
                    files[name] = payload
                else:
                    fields[name] = payload.decode("utf-8")
            if fields.get("method_id") != METHOD_ID:
                raise ValueError("method_id 应为 " + METHOD_ID)
            parameters = json.loads(fields.get("parameters", "{}"))
            if not isinstance(parameters, dict):
                raise ValueError("parameters 必须是 JSON 对象")
            operation = parameters.get("operation", "extract")
            for name in ("key", "watermark"):
                value = parameters.get(name + "_bits", "")
                if value and name not in files:
                    if not isinstance(value, str):
                        raise ValueError(name + "_bits 必须是文本")
                    files[name] = value.encode("ascii")
            required = {"original", "watermark"} if operation == "embed" else {"original", "attacked", "key"}
            if operation not in {"embed", "extract"} or not required <= files.keys():
                raise ValueError("操作无效或缺少必要文件")
            task = uuid.uuid4().hex
            folder = RESULTS / task
            folder.mkdir()
            uploads = {}
            for name, payload in files.items():
                if name not in {"original", "attacked", "key", "watermark"}:
                    raise ValueError("不支持的文件字段")
                path = folder / ("input_" + name)
                path.write_bytes(payload)
                uploads[name] = path
            started = time.perf_counter()
            artifacts, report = process(folder, parameters, uploads)
            report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
            (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            artifacts.append(("json", "处理报告", "report.json"))
            for path in folder.glob("input_*"):
                path.unlink(missing_ok=True)
            LOCK.release()
            owns_lock = False
            self.respond(200, {"message": "处理完成", "artifacts": [
                {"kind": kind, "label": label, "filename": filename,
                 "url": f"{PUBLIC_BASE}/files/{task}/{filename}"}
                for kind, label, filename in artifacts
            ]})
        except TimeoutError:
            self.close_connection = True
            self.respond(408, {"error": "上传超时，请重新上传"})
        except (ValueError, KeyError, UnicodeError, wave.Error, EOFError) as error:
            self.respond(400, {"error": str(error)})
        except Exception:
            self.log_error("算法处理失败")
            self.respond(500, {"error": "服务处理失败，请检查服务端日志和可用资源"})
        finally:
            try:
                if folder:
                    for path in folder.glob("input_*"):
                        path.unlink(missing_ok=True)
            finally:
                if owns_lock:
                    LOCK.release()


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "8000"))), Handler)
    print("A076 server listening", server.server_address, flush=True)
    server.serve_forever()
