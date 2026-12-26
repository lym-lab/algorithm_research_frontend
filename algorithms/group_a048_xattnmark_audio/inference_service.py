"""Serve the XAttnMark handoff package with an interactive case and results."""
import argparse
import base64
import csv
import io
import json
import logging
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import torch
from inference.infer import Watermarker

MAX_UPLOAD = 2 * 1024 * 1024
EXPERIMENTS = ("Table1", "Table4", "Table6", "Table7")


def read_pcm16(audio):
    with wave.open(io.BytesIO(audio), "rb") as wav:
        fmt = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype())
        frames = wav.getnframes()
        if fmt != (16000, 1, 2, "NONE") or not 16000 <= frames <= 960000:
            raise ValueError("unsupported WAV format or duration")
        data = wav.readframes(frames)
        if len(data) != 2 * frames:
            raise ValueError("truncated WAV")
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768


def envelope(x, bins=400):
    windows = np.array_split(x, min(bins, len(x)))
    return [[round(float(w.min()), 6), round(float(w.max()), 6)] for w in windows]


def wav_bytes(samples):
    pcm = np.rint(samples * 32768).clip(-32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm.tobytes())
    return buf.getvalue(), pcm.astype(np.float32) / 32768


def case_payload(inference, source, samples, message=None, strength=1.0):
    report = {"input": inference.detect(samples), "model": inference.metadata["name"],
              "checkpoint_step": inference.metadata["step"], "ema_sha256": inference.ema_sha256}
    result = {
        "report": report, "seconds": len(samples) / 16000,
        "input_wav": base64.b64encode(source).decode(),
        "waveforms": {"input": envelope(samples)},
    }
    if message is None:
        return result

    predicted = inference.embed(samples, message)
    if strength != 1.0:
        predicted = samples + strength * (predicted - samples)
    if not np.isfinite(predicted).all():
        raise RuntimeError("Non-finite model output")
    encoded, output = wav_bytes(predicted)
    decoded = inference.detect(output)
    bits = f"{message:016b}"
    matches = sum(a == b for a, b in zip(bits, decoded["raw_bits"]))
    residual = output - samples
    noise = float(np.mean(residual ** 2))
    signal = float(np.mean(samples ** 2))
    snr = float(10 * np.log10(signal / noise)) if signal > 0 and noise > 0 else None
    report.update(
        requested=message, requested_bits=bits, strength=strength, output=decoded,
        verified=decoded["detected"] and decoded["message"] == message,
        bit_matches=matches, bit_total=16, waveform_snr=snr,
        residual_rms=noise ** 0.5,
        clipped_fraction=float(np.mean((predicted < -1) | (predicted > 32767 / 32768))),
    )
    result["output_wav"] = base64.b64encode(encoded).decode()
    result["waveforms"].update(output=envelope(output), residual=envelope(residual))
    return result


class App:
    def __init__(self, model_dir, device):
        self.model = Watermarker(model_dir, device)
        self.lock = threading.Lock()
        self.device = device
        self.step = self.model.metadata["step"]
        self.sample = (model_dir / "samples/xattnmark_audio/input.wav").read_bytes()
        self.case = self.run(self.sample, 2026)
        self.results = {}
        for name in EXPERIMENTS:
            with (model_dir / "results" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
                self.results[name] = list(csv.DictReader(stream))

    def run(self, audio, message, strength=1.0):
        x = read_pcm16(audio)
        with self.lock:
            return case_payload(self.model, audio, x, message, strength)


class Handler(BaseHTTPRequestHandler):
    server_version = "XAttnMarkDemo"

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def send_data(self, code, data, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self' blob:; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def json(self, code, obj):
        self.send_data(code, json.dumps(obj, ensure_ascii=False, allow_nan=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        route = urlsplit(self.path).path
        app = self.server.app
        assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                  "/styles.css": ("styles.css", "text/css")}
        if self.server.static_dir and route in assets:
            filename, mime = assets[route]
            self.send_data(200, (self.server.static_dir / filename).read_bytes(), mime + "; charset=utf-8")
        elif route == "/healthz":
            self.json(200, {"ready": True, "device": app.device, "checkpoint_step": app.step,
                            "model": app.model.metadata["name"], "ema_sha256": app.model.ema_sha256,
                            "identity_threshold": app.model.metadata["thresholds"]["identity"],
                            "demo_verified": app.case["report"]["verified"]})
        elif route == "/api/case":
            self.json(200, app.case)
        elif route == "/api/results":
            self.json(200, app.results)
        else:
            self.json(404, {"error": "找不到此资源。"})


    def do_POST(self):
        parsed = urlsplit(self.path)
        if parsed.path != "/api/analyze":
            self.json(404, {"error": "找不到此接口。"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if not 0 < length <= MAX_UPLOAD:
            self.json(413, {"error": "请选择不超过 2 MiB 的 WAV。"})
            return
        if self.headers.get_content_type() not in {"audio/wav", "audio/x-wav", "application/octet-stream"}:
            self.json(415, {"error": "请求内容必须是 WAV 文件。"})
            return
        args = parse_qs(parsed.query, keep_blank_values=True)
        mode = args.get("mode", ["embed"])[0]
        raw_message = args.get("message", ["2026"])[0]
        raw_strength = args.get("strength", ["1"])[0]
        if mode not in ("embed", "detect") or (mode == "embed" and (
            not raw_message.isascii() or not raw_message.isdecimal() or len(raw_message) > 5 or
            int(raw_message) > 65535
        )):
            self.json(400, {"error": "嵌入消息必须是 0–65535 的整数。"})
            return
        if mode == "embed" and raw_strength not in {"1", "1.0", "0.5"}:
            self.json(400, {"error": "水印强度必须是 1.0 或 0.5 倍。"})
            return
        try:
            audio = self.rfile.read(length)
            if len(audio) != length:
                raise ValueError("truncated request")
            response = (
                self.server.app.run(audio, int(raw_message), float(raw_strength))
                if mode == "embed" else self.server.app.run(audio, None)
            )
        except (wave.Error, ValueError, EOFError):
            self.json(422, {"error": "需要 16 kHz、单声道、PCM16 WAV，时长 1–60 秒。"})
            return
        except (RuntimeError, OSError):
            logging.exception("WAV processing failed")
            self.json(500, {"error": "推理失败，请查看服务日志。"})
            return
        self.json(200, response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--static-dir", type=Path, help="Optional standalone workbench assets")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    app = App(args.model_dir.resolve(), args.device)
    if not app.case["report"]["verified"] or app.case["report"]["input"]["detected"]:
        parser.exit(1, "Bundled demonstration did not pass readback.\n")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.app = app
        server.static_dir = args.static_dir.resolve() if args.static_dir else None
        print(f"Serving XAttnMark step {app.step} ({app.device})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
