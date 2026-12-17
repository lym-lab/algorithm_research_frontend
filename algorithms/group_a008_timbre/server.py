"""Local HTTP adapter for the upstream TimbreWatermarking inference model."""
import ast
import json
import os
import secrets
import sys
import threading
import time
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from math import gcd
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import soundfile as sf
import torch
import yaml
from scipy.signal import resample_poly

ROOT = Path(os.environ["TIMBRE_MODEL_DIR"]).resolve()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from model.conv2_mel_modules import Encoder, Decoder

process = yaml.safe_load(Path("config/process.yaml").read_text())
model = yaml.safe_load(Path("config/model.local.yaml").read_text())
train = yaml.safe_load(Path("config/train.local.yaml").read_text())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sr = process["audio"]["sample_rate"]
length = train["watermark"]["length"]
win = process["audio"]["win_len"]
dim = model["dim"]["embedding"]
encoder = Encoder(process, model, length, win, dim,
                  nlayers_encoder=model["layer"]["nlayers_encoder"],
                  attention_heads=model["layer"]["attention_heads_encoder"]).to(device)
decoder = Decoder(process, model, length, win, dim,
                  nlayers_decoder=model["layer"]["nlayers_decoder"],
                  attention_heads=model["layer"]["attention_heads_decoder"]).to(device)
weights = torch.load(ROOT / "results/ckpt/pth" / model["test"]["model_name"], map_location=device)
encoder.load_state_dict(weights["encoder"])
mismatch = decoder.load_state_dict(weights["decoder"], strict=False)
if any(not key.startswith("vocoder.") for key in mismatch.missing_keys + mismatch.unexpected_keys):
    raise RuntimeError(f"Decoder mismatch: {mismatch}")
encoder.eval()
decoder.eval()
bits = np.asarray(ast.literal_eval(Path("results/wmpool.txt").read_text().splitlines()[0]), dtype=np.int64)
msg = torch.tensor(bits * 2 - 1, dtype=torch.float32, device=device).reshape(1, 1, -1)

origins = set(os.environ.get("TIMBRE_ALLOWED_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:4173,http://localhost:4173").split(","))
files = {}
lock = threading.Lock()
inference_lock = threading.Lock()
port = 7891
ttl = 900

def store(data, content_type, ext):
    token = secrets.token_urlsafe(24) + "." + ext
    with lock:
        now = time.monotonic()
        for k in list(files):
            if now - files[k][0] > ttl:
                del files[k]
        if len(files) >= 128:
            del files[next(iter(files))]
        files[token] = (now, content_type, data)
    return f"http://127.0.0.1:{port}/files/{token}"

def read_audio(data):
    with sf.SoundFile(BytesIO(data)) as f:
        if f.format not in ("WAV", "WAVEX") or not 8000 <= f.samplerate <= 96000 or not 1 <= f.channels <= 8:
            raise ValueError("请上传有效 WAV 音频")
        if not 0.5 <= len(f) / f.samplerate <= 12:
            raise ValueError("音频时长须为 0.5～12 秒")
        rate = f.samplerate
        y = f.read(dtype="float32", always_2d=True).mean(axis=1)
    if rate != sr:
        g = gcd(rate, sr)
        y = resample_poly(y, sr // g, rate // g)
    if not np.isfinite(y).all():
        raise ValueError("音频包含无效数值")
    return torch.from_numpy(y.copy()).to(device).reshape(1, 1, -1)

class Handler(BaseHTTPRequestHandler):
    def reply(self, status, mime, data):
        self.send_response(status)
        origin = self.headers.get("Origin")
        if origin in origins:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message):
        self.reply(status, "application/json", json.dumps({"error": message}, ensure_ascii=False).encode())

    def allowed(self):
        origin = self.headers.get("Origin")
        return origin is None or origin in origins

    def do_OPTIONS(self):
        if not self.allowed():
            return self.error(403, "来源未授权")
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", self.headers.get("Origin", ""))
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Vary", "Origin")
        self.end_headers()

    def do_GET(self):
        if not self.allowed():
            return self.error(403, "来源未授权")
        path = urlsplit(self.path).path
        token = path.removeprefix("/files/")
        with lock:
            entry = files.get(token) if path.startswith("/files/") else None
        if entry is None or time.monotonic() - entry[0] > ttl:
            return self.error(404, "结果不存在或已过期")
        self.reply(200, entry[1], entry[2])

    def do_POST(self):
        if not self.allowed():
            return self.error(403, "来源未授权")
        if urlsplit(self.path).path != "/process":
            return self.error(404, "接口不存在")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 21 * 1024 * 1024:
                raise ValueError("请求过大或为空")
            content_type = self.headers.get("Content-Type", "")
            if not content_type.startswith("multipart/form-data"):
                raise ValueError("需要 multipart/form-data")
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError("请求不完整")
            form = BytesParser(policy=default).parsebytes(
                b"Content-Type: " + content_type.encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + body)
            if not form.is_multipart():
                raise ValueError("表单格式错误")
            parts = {}
            for part in form.iter_parts():
                name = part.get_param("name", header="content-disposition")
                if name in parts:
                    raise ValueError("字段重复")
                parts[name] = part.get_payload(decode=True)
            if parts.get("method_id", b"").decode() != "group_a008_timbre":
                raise ValueError("方法 ID 不匹配")
            params = json.loads(parts.get("parameters", b"{}"))
            mode = params.get("operation", "embed")
            if mode not in ("embed", "extract") or set(params) - {"operation"}:
                raise ValueError("操作参数无效")
            audio = parts.get("audio")
            if not audio or len(audio) > 20 * 1024 * 1024:
                raise ValueError("请提供不超过 20 MB 的 WAV")
            with inference_lock, torch.inference_mode():
                x = read_audio(audio)
                if mode == "embed":
                    y, _ = encoder.test_forward(x, msg)
                    buf = BytesIO()
                    sf.write(buf, y.cpu().numpy().reshape(-1), sr, format="WAV", subtype="PCM_16")
                    artifacts = [{"kind": "audio", "label": "带水印音频", "filename": "marked.wav",
                                  "url": store(buf.getvalue(), "audio/wav", "wav")}]
                else:
                    pred = (decoder.test_forward(x) >= 0).cpu().numpy().flatten().astype(int)
                    report = {"target": bits.tolist(), "decoded": pred.tolist(),
                              "bit_match_rate": float(np.mean(pred == bits))}
                    data = json.dumps(report, ensure_ascii=False, indent=2).encode()
                    artifacts = [{"kind": "json", "label": "水印提取报告", "filename": "report.json",
                                  "url": store(data, "application/json", "json")}]
            self.reply(200, "application/json", json.dumps(
                {"message": "处理完成", "artifacts": artifacts}, ensure_ascii=False).encode())
        except (ValueError, TypeError, KeyError, UnicodeError) as exc:
            self.error(400, str(exc))
        except Exception:
            import traceback
            traceback.print_exc()
            self.error(500, "推理失败，请查看服务日志")

if __name__ == "__main__":
    print(f"A008 adapter listening on http://127.0.0.1:{port}/process ({device})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
