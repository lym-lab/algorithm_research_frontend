"""Local multipart adapter for the V3 short-text profile."""
import io
import json
import secrets
import time
import wave
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
from audio_watermark.payload import bits_text, text_bits
from audio_watermark.v3 import embed_v3, extract_v3

METHOD = "lwt_v3_audio"
LIMIT = 4 * 1024**2
ORIGINS = {f"http://{host}:{port}" for host in ("127.0.0.1", "localhost")
           for port in (5173, 4173)}
files = {}


def process(data, params):
    if not isinstance(params, dict) or set(params) - {"action", "message", "sync"}:
        raise ValueError("参数格式错误")
    action = params.get("action")
    sync = params.get("sync", True)
    if action not in ("embed", "extract") or type(sync) is not bool:
        raise ValueError("请检查操作类型和偏移搜索开关")
    if not 0 < len(data) <= LIMIT:
        raise ValueError("请上传不超过 4 MiB 的 WAV")
    try:
        with wave.open(io.BytesIO(data)) as wav:
            n = wav.getnframes()
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 44100):
                raise ValueError
            raw = wav.readframes(n)
            if len(raw) != n * 2 or n < 21 * 1024:
                raise ValueError
    except Exception as exc:
        raise ValueError("需完整的 44.1 kHz、单声道、16 位 PCM WAV，至少 21504 点") from exc
    x = np.frombuffer(raw, "<i2").astype(float) / 32768
    outputs = []
    report = {"action": action, "samples": n, "sample_rate": 44100}
    if action == "embed":
        message = params.get("message", "")
        if not isinstance(message, str) or not message.strip() or len(message.encode()) > 22:
            raise ValueError("短句不能为空，UTF-8 编码最多 22 字节")
        bits = text_bits(message, 256)
        y, copies = embed_v3(x, bits)
        pcm = np.rint(y * 32768).astype("<i2")
        stream = io.BytesIO()
        with wave.open(stream, "wb") as wav:
            wav.setparams((1, 2, 44100, 0, "NONE", "NONE"))
            wav.writeframes(pcm.tobytes())
        outputs.append(("audio", "watermark.wav", "audio/wav", stream.getvalue()))
        z = pcm.astype(float) / 32768
        result = extract_v3(z, 256)
        report.update(copies=copies, ber_percent=float(np.mean(bits != result["bits"]) * 100),
                      snr_db=round(float(10 * np.log10((x @ x) / max(np.sum((z-x)**2), 1e-15))), 3))
    else:
        result = extract_v3(x, 256, search=32 if sync else 0)
    frame = bits_text(result["bits"])
    if not result["valid"] or not frame["valid"]:
        raise ValueError("未读到通过校验的 V3 短句，请检查音频和版本")
    report.update(text=frame["text"], shift=result["shift"])
    outputs.append(("json", "report.json", "application/json",
                    json.dumps(report, ensure_ascii=False, indent=2).encode()))
    return "校验通过 · " + frame["text"], outputs


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        origin = self.headers.get("Origin")
        if origin in ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.reply(204, b"")

    def do_GET(self):
        item = files.get(self.path)
        if item and item[0] > time.monotonic():
            self.reply(200, item[2], item[1])
        else:
            self.reply(404, {"error": "文件不存在或已过期，请重新处理"})

    def do_POST(self):
        if self.path != "/process" or self.headers.get("Origin") not in ORIGINS | {None}:
            return self.reply(403, {"error": "请使用本机 5173 或 4173 端口的前端"})
        try:
            self.connection.settimeout(20)
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= LIMIT + 65536:
                raise ValueError("上传文件过大或请求为空")
            header = self.headers.get("Content-Type", "")
            if self.headers.get_content_type() != "multipart/form-data":
                raise ValueError("需要 multipart/form-data")
            form = BytesParser(policy=default).parsebytes(
                f"Content-Type: {header}\r\n\r\n".encode() + self.rfile.read(size))
            fields = {part.get_param("name", header="content-disposition"):
                      part.get_payload(decode=True) for part in form.iter_parts()}
            if set(fields) != {"method_id", "parameters", "audio"} or fields["method_id"] != METHOD.encode():
                raise ValueError("缺少必要字段或方法不匹配")
            message, outputs = process(fields["audio"], json.loads(fields["parameters"]))
        except ValueError as exc:
            return self.reply(400, {"error": str(exc)})
        except Exception:
            return self.reply(400, {"error": "请检查上传的文件及参数"})
        artifacts = []
        for kind, name, mime, data in outputs:
            url = "/files/" + secrets.token_hex(16) + "/" + name
            while len(files) >= 32:
                files.pop(next(iter(files)))
            files[url] = (time.monotonic() + 600, mime, data)
            artifacts.append(dict(kind=kind, label="水印音频" if kind=="audio" else "校验报告",
                                  filename=name, url=url))
        self.reply(200, dict(message=message, artifacts=artifacts))


class Server(HTTPServer):
    def service_actions(self):
        for path, item in list(files.items()):
            if item[0] <= time.monotonic():
                del files[path]


if __name__ == "__main__":
    with Server(("127.0.0.1", 8765), Handler) as server:
        print("http://127.0.0.1:8765/process", flush=True)
        server.serve_forever()
