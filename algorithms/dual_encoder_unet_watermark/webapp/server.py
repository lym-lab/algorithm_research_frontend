"""音频水印演示服务：纯标准库实现，支持多套模型切换。

接口：
    GET  /                      前端页面
    GET  /api/models            可用模型列表
    GET  /api/health            健康检查（默认模型）
    POST /api/embed?model=ID    body 为 WAV 字节，返回 JSON（指标 + 音频地址）
    GET  /audio/<id>/<kind>     kind 为 orig 或 wm
    GET  /sample.wav?model=ID   对应模型的示例音频

启动：
    python webapp/server.py --port 8000 \
        --models "20bit=checkpoints/curric20_long.pt,100bit=checkpoints/fma_resL5.pt"
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import re
import sys
import time
import uuid
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.data import resample_linear, write_wav
from src.dsp import (
    STFTConfig,
    fit_length,
    istft,
    magnitude_phase,
    merge_bands,
    split_bands,
)
from src.metrics import bit_accuracy, snr_db
from src.models import AudioWatermarkNet

MAX_BODY = 40 * 1024 * 1024
ID_RE = re.compile(r"^[0-9a-f]{12}$")

STATE: dict = {"models": {}, "default": None}

PLATFORM_DIR = ROOT / "outputs" / "platform"
PLATFORM_SAMPLE_DIR = ROOT / "webapp" / "platform_samples"
WEIGHT_FILES = {"fma_ilv2_snr10.pt", "fma_ilv2_norm.pt", "curric20_long.pt"}


def parse_multipart(body: bytes, content_type: str) -> tuple[dict, dict]:
    """解析 multipart/form-data：返回 (普通字段, {字段名: (文件名, 字节)})。

    平台前端（src/services/algorithms.js）发送：
      input_file=<file>、method_id=<str>、parameters=<JSON 字符串>
    """
    m = re.search(r'boundary=(?:"([^"]+)"|([^;]+))', content_type or "")
    if not m:
        raise ValueError("请求必须是 multipart/form-data")
    boundary = (m.group(1) or m.group(2)).strip()
    delim = b"--" + boundary.encode("latin-1")
    fields: dict = {}
    files: dict = {}
    for part in body.split(delim)[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        head, sep, data = part.partition(b"\r\n\r\n")
        if not sep:
            continue
        if data.endswith(b"\r\n"):
            data = data[:-2]
        hs = head.decode("utf-8", "replace")
        nm = re.search(r'name="([^"]*)"', hs)
        if not nm:
            continue
        name = nm.group(1)
        fn = re.search(r'filename="([^"]*)"', hs)
        if fn is not None:
            files[name] = (fn.group(1), data)
        else:
            fields[name] = data.decode("utf-8", "replace")
    return fields, files


def load_one(path: str, label: str, seed: int = 0):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = STFTConfig(duration=ck.get("duration", 2.0))
    model = AudioWatermarkNet(
        num_bits=ck["num_bits"],
        base=ck.get("base", 12),
        dec_channels=(32, 32, 32, 32),
        pool=ck.get("pool", "mean"),
        dual=ck.get("dual", True),
        use_mass=ck.get("use_mass", True),
    )
    model.load_state_dict(ck["model"])
    # 嵌入参数不是权重，必须从 checkpoint 恢复，否则会用构造默认值，
    # 表现为"训练时好好的，线上一上线就掉 20 个点"（本项目的真实踩坑）
    model.encoder.res_scale = ck.get("res_scale", 0.1)
    model.encoder.res_norm = ck.get("res_norm", False)
    model.encoder.res_rms = ck.get("res_rms", 0.08)
    model.encoder.res_floor = ck.get("res_floor", 0.0)
    model.encoder.res_floor_rel = ck.get("res_floor_rel", 0.0)
    model.encoder.res_floor_global = ck.get("res_floor_global", 0.0)
    model.encoder.wm_band_hz = ck.get("wm_band_hz", 0.0)
    model.input_norm = ck.get("input_norm", False)
    model.encoder.res_mode = ck.get("res_mode", "mul")
    model.layout = ck.get("layout", "block")
    model.decoder.freq_weight = ck.get("freq_weight", "mean")
    model.decoder.layout = ck.get("layout", "block")
    model.eval()
    g = torch.Generator().manual_seed(seed)
    bits = (torch.rand(1, ck["num_bits"], generator=g) > 0.5).float()
    return {
        "model": model,
        "cfg": cfg,
        "bits": bits,
        "num_bits": ck["num_bits"],
        "duration": cfg.duration,
        "label": label,
        "ckpt": path,
        "pool": ck.get("pool", "mean"),
    }


def decode_wav(data: bytes) -> tuple[torch.Tensor, int]:
    with wave.open(io.BytesIO(data), "rb") as f:
        sr = f.getframerate()
        ch = f.getnchannels()
        width = f.getsampwidth()
        raw = f.readframes(f.getnframes())
    if width != 2:
        raise ValueError(f"只支持 16-bit PCM，收到 {width * 8}-bit")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return torch.from_numpy(x.copy()), sr


@torch.no_grad()
def embed_pipeline(m: dict, wav: torch.Tensor, sr: int):
    """嵌入用主模型；若配置了集成（"a.pt+b.pt"），解码对多模型 logits 取平均。

    集成给我们互补的两头：snr10 抗噪强（雨声/加噪/键盘）、norm 版抗音量。
    两者的 logits 平均能同时拿到（见 §33：99.85/99.88/99.48，音量满 100%）。
    """
    cfg = m["cfg"]
    wav = fit_length(resample_linear(wav, sr, cfg.sample_rate), cfg.num_samples).unsqueeze(0)
    mag, phase = magnitude_phase(wav, cfg)
    low, high = split_bands(mag, cfg)
    low_wm = m["model"].embed(low, m["bits"])
    wav_wm = istft(torch.polar(merge_bands(low_wm, high, cfg), phase), cfg, cfg.num_samples)

    mag2, _ = magnitude_phase(wav_wm, cfg)
    low2, _ = split_bands(mag2, cfg)
    members = m.get("models") or [m["model"]]
    logits = sum(md.extract(low2) for md in members) / len(members)
    return wav, wav_wm, logits


class Handler(BaseHTTPRequestHandler):
    server_version = "WMReproDemo/2.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Expose-Headers", "Content-Length, Content-Type")

    def _base_url(self) -> str:
        host = self.headers.get("Host") or "127.0.0.1:8000"
        proto = self.headers.get("X-Forwarded-Proto", "http")
        return f"{proto}://{host}"

    def _json(self, obj, status=HTTPStatus.OK):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: pathlib.Path, ctype: str):
        if not path.exists():
            self._json({"error": f"文件不存在：{path.name}"}, HTTPStatus.NOT_FOUND)
            return
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Disposition", f'inline; filename="{path.name}"')
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _query(self) -> dict:
        return parse_qs(urlsplit(self.path).query)

    def _pick_model(self, q: dict) -> dict:
        mid = (q.get("model") or [STATE["default"]])[0]
        return STATE["models"].get(mid) or STATE["models"][STATE["default"]]

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "86400")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = urlsplit(self.path).path
        q = self._query()

        if path == "/platform/health":
            self._json(
                {
                    "ok": True,
                    "service": "audio_watermark_unet",
                    "default_model": STATE["default"],
                    "models": list(STATE["models"].keys()),
                    "process_endpoint": f"{self._base_url()}/platform/process",
                    "cors": "*",
                }
            )
            return

        if path.startswith("/platform/samples/"):
            parts = [p for p in path[len("/platform/samples/"):].split("/") if p]
            if len(parts) != 2 or any(p in (".", "..") for p in parts) or not parts[1].endswith(".wav"):
                self._json({"error": "bad sample path"}, HTTPStatus.BAD_REQUEST)
                return
            self._file(PLATFORM_SAMPLE_DIR / parts[0] / parts[1], "audio/wav")
            return

        if path.startswith("/platform/files/"):
            name = path[len("/platform/files/"):]
            if not re.match(r"^[0-9a-f]{12}_(wm\.wav|report\.json)$", name):
                self._json({"error": "bad file name"}, HTTPStatus.BAD_REQUEST)
                return
            ctype = "audio/wav" if name.endswith(".wav") else "application/json; charset=utf-8"
            self._file(PLATFORM_DIR / name, ctype)
            return

        if path.startswith("/platform/weights/"):
            name = path[len("/platform/weights/"):]
            if name not in WEIGHT_FILES:
                self._json({"error": "weight not available"}, HTTPStatus.NOT_FOUND)
                return
            self._file(ROOT / "checkpoints" / name, "application/octet-stream")
            return

        if path in ("/", "/index.html"):
            self._file(ROOT / "webapp" / "index.html", "text/html; charset=utf-8")

        elif path == "/api/models":
            self._json(
                {
                    "default": STATE["default"],
                    "models": [
                        {
                            "id": mid,
                            "label": m["label"],
                            "bits": m["num_bits"],
                            "duration": m["duration"],
                            "sample": f"/sample.wav?model={mid}",
                        }
                        for mid, m in STATE["models"].items()
                    ],
                }
            )

        elif path == "/api/health":
            m = self._pick_model(q)
            self._json(
                {
                    "ok": True,
                    "model": STATE["default"],
                    "bits": m["num_bits"],
                    "duration": m["duration"],
                    "sample_rate": m["cfg"].sample_rate,
                    "ckpt": m["ckpt"],
                }
            )

        elif path == "/sample.wav":
            m = self._pick_model(q)
            self._file(ROOT / "webapp" / f"sample_{m['num_bits']}bit.wav", "audio/wav")

        elif path.startswith("/audio/"):
            parts = path.strip("/").split("/")
            if len(parts) != 3 or not ID_RE.match(parts[1]) or parts[2] not in ("orig", "wm"):
                self._json({"error": "bad path"}, HTTPStatus.BAD_REQUEST)
                return
            self._file(ROOT / "outputs" / "web" / f"{parts[1]}_{parts[2]}.wav", "audio/wav")

        else:
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def _platform_process(self):
        """平台协议：multipart input_file + parameters -> {message, artifacts}。"""
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            self._json({"error": f"请求体为空或超过 {MAX_BODY // 1024 // 1024} MB"}, HTTPStatus.BAD_REQUEST)
            return
        raw = self.rfile.read(length)
        try:
            fields, files = parse_multipart(raw, self.headers.get("Content-Type", ""))
        except Exception as exc:
            self._json({"error": f"表单解析失败：{exc}"}, HTTPStatus.BAD_REQUEST)
            return

        if "input_file" not in files:
            self._json({"error": "缺少音频素材字段 input_file（需上传 WAV 文件）"}, HTTPStatus.BAD_REQUEST)
            return
        filename, data = files["input_file"]
        if not data:
            self._json({"error": "上传的 input_file 为空"}, HTTPStatus.BAD_REQUEST)
            return

        try:
            params = json.loads(fields.get("parameters") or "{}")
            if not isinstance(params, dict):
                raise ValueError("parameters 必须是 JSON 对象")
        except Exception as exc:
            self._json({"error": f"parameters 解析失败：{exc}"}, HTTPStatus.BAD_REQUEST)
            return

        mode = str(params.get("watermark_mode") or "100bit")
        if mode not in ("100bit", "20bit"):
            self._json({"error": f"watermark_mode 只支持 100bit / 20bit，收到 {mode!r}"}, HTTPStatus.BAD_REQUEST)
            return
        m = STATE["models"].get(mode)
        if m is None:
            self._json({"error": f"服务未加载模型 {mode}"}, HTTPStatus.SERVICE_UNAVAILABLE)
            return

        t0 = time.time()
        try:
            wav, sr = decode_wav(data)
            input_seconds = round(len(wav) / float(sr), 3)
            wav_o, wav_w, logits = embed_pipeline(m, wav, sr)
            acc = bit_accuracy(logits, m["bits"]).item()
            snr = snr_db(wav_o, wav_w).mean().item()
        except Exception as exc:
            self._json({"error": f"音频处理失败（仅支持 16-bit PCM WAV）：{exc}"}, HTTPStatus.BAD_REQUEST)
            return

        wid = uuid.uuid4().hex[:12]
        PLATFORM_DIR.mkdir(parents=True, exist_ok=True)
        out_wav = PLATFORM_DIR / f"{wid}_wm.wav"
        out_report = PLATFORM_DIR / f"{wid}_report.json"
        write_wav(out_wav, wav_w[0], m["cfg"].sample_rate)

        stem = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff._-]+", "_", pathlib.Path(filename).stem).strip("_") or "audio"
        report = {
            "method_id": fields.get("method_id") or "audio_watermark_unet",
            "watermark_mode": mode,
            "payload_bits": m["num_bits"],
            "embedding_snr_db": round(snr, 2),
            "bit_accuracy_percent": round(acc * 100, 2),
            "bit_accuracy_clean_channel": True,
            "input_filename": filename,
            "input_duration_sec": input_seconds,
            "processed_duration_sec": m["duration"],
            "sample_rate_hz": m["cfg"].sample_rate,
            "model": m["label"],
            "checkpoint": m["ckpt"],
            "elapsed_sec": round(time.time() - t0, 2),
            "note": "Clean-channel embed and blind readback. 25-attack robustness is measured offline; see project report.",
        }
        out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        base = self._base_url()
        self._json(
            {
                "message": f"已嵌入 {m['num_bits']} bit 水印（{mode}）：嵌入 SNR {snr:.2f} dB，读回准确率 {acc * 100:.2f}%。",
                "artifacts": [
                    {
                        "kind": "audio",
                        "label": f"含水印音频（{m['num_bits']} bit）",
                        "filename": f"{stem}_watermarked.wav",
                        "url": f"{base}/platform/files/{out_wav.name}",
                    },
                    {
                        "kind": "json",
                        "label": "嵌入验证报告",
                        "filename": f"{stem}_report.json",
                        "url": f"{base}/platform/files/{out_report.name}",
                    },
                ],
            }
        )

    def do_POST(self):
        path = urlsplit(self.path).path
        if path == "/platform/process":
            self._platform_process()
            return
        if not path.startswith("/api/embed"):
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return

        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            self._json(
                {"error": f"请求体为空或超过 {MAX_BODY // 1024 // 1024} MB"},
                HTTPStatus.BAD_REQUEST,
            )
            return
        data = self.rfile.read(length)

        m = self._pick_model(self._query())
        t0 = time.time()
        try:
            wav, sr = decode_wav(data)
            wav_o, wav_w, logits = embed_pipeline(m, wav, sr)
        except Exception as exc:
            self._json({"error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.BAD_REQUEST)
            return

        acc = bit_accuracy(logits, m["bits"]).item()
        snr = snr_db(wav_o, wav_w).mean().item()

        wid = uuid.uuid4().hex[:12]
        out_dir = ROOT / "outputs" / "web"
        out_dir.mkdir(parents=True, exist_ok=True)
        write_wav(out_dir / f"{wid}_orig.wav", wav_o[0], m["cfg"].sample_rate)
        write_wav(out_dir / f"{wid}_wm.wav", wav_w[0], m["cfg"].sample_rate)

        self._json(
            {
                "id": wid,
                "model": m["label"],
                "snr": round(snr, 2),
                "acc": round(acc * 100, 2),
                "bits": [int(b) for b in m["bits"][0].tolist()],
                "pred": [int(p) for p in (logits[0] > 0).float().tolist()],
                "sr": m["cfg"].sample_rate,
                "seconds": m["duration"],
                "elapsed": round(time.time() - t0, 2),
                "orig_url": f"/audio/{wid}/orig",
                "wm_url": f"/audio/{wid}/wm",
            }
        )


def parse_models(spec: str) -> dict:
    """spec: "id=path[+path...],id=path"。同一 id 用 + 连接多个权重 = 解码器集成。"""
    out = {}
    for item in spec.split(","):
        if not item.strip():
            continue
        mid, _, path = item.partition("=")
        out[mid.strip()] = path.strip() or "checkpoints/curric20_long.pt"
    return out


def load_group(ckpt_spec: str, mid: str, label: str) -> dict:
    """加载一个模型组：单个权重直通；"a.pt+b.pt" 表示嵌入用 a、解码取两者 logits 平均。"""
    parts = [p.strip() for p in ckpt_spec.split("+") if p.strip()]
    entries = []
    for p in parts:
        path = pathlib.Path(p)
        if not path.is_absolute():
            path = ROOT / p
        if not path.exists():
            raise FileNotFoundError(str(path))
        entries.append(load_one(str(path), label))
    if len({e["num_bits"] for e in entries}) != 1:
        raise ValueError(f"{mid}: 集成成员的载荷不一致 {[e['num_bits'] for e in entries]}")
    m = dict(entries[0])
    m["models"] = [e["model"] for e in entries]
    m["ckpt"] = "+".join(pathlib.Path(p).name for p in parts)
    m["ensemble"] = len(entries)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument(
        "--models",
        default="20bit=checkpoints/curric20_long.pt,100bit=checkpoints/fma_ilv2_snr10.pt+checkpoints/fma_ilv2_norm.pt",
        help='多模型用逗号分隔，如 "20bit=a.pt,100bit=b.pt"',
    )
    ap.add_argument("--labels", default="20 bit / 2 s,100 bit / 10 s", help='可选')
    args = ap.parse_args()

    spec = parse_models(args.models)
    labels = args.labels.split(",") if args.labels else []

    for i, (mid, ckpt) in enumerate(spec.items()):
        label = labels[i].strip() if i < len(labels) else mid
        try:
            m = load_group(ckpt, mid, label)
        except FileNotFoundError as e:
            print(f"[跳过] {mid}: {e} 不存在")
            continue
        STATE["models"][mid] = m
        print(
            f"已加载 {mid:<8} {label:<16} {m['num_bits']:>3} bit | "
            f"{m['duration']}s | {m['ckpt']}" + (f"（集成 ×{m['ensemble']}）" if m.get('ensemble', 1) > 1 else "")
        )

    if not STATE["models"]:
        print("没有可用模型", file=sys.stderr)
        return 2
    STATE["default"] = next(iter(STATE["models"]))

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"默认模型 {STATE['default']} | 服务已启动 http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
