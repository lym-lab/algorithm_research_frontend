"""WAKE 音频后置水印 · 课程平台 multipart 接口。

与仓库内其他方法共用同一套课程前端协议：
  POST /api/course/process
    表单字段：input_file（音频）、method_id、parameters（JSON 字符串）。
  成功返回 200 与 JSON：{"message": ..., "artifacts": [...]}。

结果只保存在服务进程内存，最长 15 分钟、最多最近 16 批，不写入项目目录。
模型权重不随仓库提交；缺权重时接口返回可理解的错误说明，详见本目录 README。

启动：
  python3 service.py --ckpt checkpoints/wake_toy.pt --port 8766
"""
import argparse
import io
import json
import os
import secrets
import time
from collections import OrderedDict
from threading import Timer

import numpy as np
import soundfile as sf
import torch
from flask import Blueprint, Flask, jsonify, request, send_file

from attacks import ATTACKS, apply_attack
from wake_core import bit_ber, load_generator_from_ckpt

SR, CLIP = 16000, 16000
METHOD_ID = "audio_wake_watermark"
ORIGINS = frozenset(f"http://{host}:{port}" for host in ("127.0.0.1", "localhost")
                    for port in (5173, 4173))
MAX_AUDIO_MB = 12

# 平台下拉项与 attacks.py 内部代号的映射；clean 即不施加攻击。
ATTACK_OPTIONS = ["clean", "NA", "UD", "RN", "PN", "LF", "HF", "BF", "BA", "DA", "SA"]


class Results:
    """每次请求独立缓存，过期和容量淘汰都以整批为单位。"""

    def __init__(self, seconds=900, capacity=16):
        self.seconds = seconds
        self.capacity = capacity
        self.entries = OrderedDict()
        from threading import Lock
        self.mutex = Lock()

    def expire(self, key):
        with self.mutex:
            self.entries.pop(key, None)

    def put(self, files):
        key = secrets.token_urlsafe(24)
        content, artifacts = {}, []
        for f in files:
            name = f["name"]
            mime = "audio/wav" if f["audio"] else "application/json"
            content[name] = (f["data"], mime)
            artifacts.append(dict(kind="audio" if f["audio"] else "json",
                                  filename=name, label=f["label"],
                                  url=f"/api/course/results/{key}/{name}"))
        timer = Timer(self.seconds, self.expire, (key,))
        timer.daemon = True
        with self.mutex:
            if len(self.entries) >= self.capacity:
                _, (_, _, previous) = self.entries.popitem(last=False)
                previous.cancel()
            self.entries[key] = (time.monotonic() + self.seconds, content, timer)
        timer.start()
        return artifacts

    def get(self, key, name):
        with self.mutex:
            record = self.entries.get(key)
            if not record or time.monotonic() >= record[0]:
                return None
            return record[1].get(name)


MODEL = {"gen": None, "info": {}, "ckpt": None}


def ensure_model(ckpt):
    if MODEL["gen"] is None or MODEL["ckpt"] != ckpt:
        gen, info = load_generator_from_ckpt(ckpt, "cpu")
        MODEL.update(gen=gen, info=info, ckpt=ckpt)
    return MODEL["gen"], MODEL["info"]


# --------------------------------------------------------------------------- 工具
def load_audio_bytes(data):
    y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        y = resample_poly(y, SR, sr).astype(np.float32)
    if len(y) < CLIP:
        y = np.pad(y, (0, CLIP - len(y)))
    return y


def to_chunks(y):
    n = len(y) // CLIP
    chunks = [y[i * CLIP:(i + 1) * CLIP] for i in range(n)]
    rest = y[n * CLIP:]
    if len(rest):
        chunks.append(np.pad(rest, (0, CLIP - len(rest))))
    return torch.from_numpy(np.stack(chunks)).float()


def parse_payload(text, required=True):
    bits = [c for c in (text or "") if c in "01"]
    if required and len(bits) != 32:
        raise ValueError("水印消息需要 32 个 0 或 1。")
    if not required and not bits:
        return None, ""
    if len(bits) != 32:
        raise ValueError("水印消息需要 32 个 0 或 1。")
    return torch.tensor([[float(b) for b in bits]]).float(), "".join(bits)


def parse_key(text):
    vals = [int(v) for v in (text or "").replace(" ", "").split(",") if v != ""]
    if len(vals) != 8 or any(not 1 <= v <= 9 for v in vals):
        raise ValueError("key 需要 8 个 1~9 的整数，逗号分隔。")
    return torch.tensor([float(v) for v in vals])


def snr_db(x, y):
    noise = float(np.sum((x - y) ** 2))
    if noise == 0:
        return 99.0
    return float(10 * np.log10(float(np.sum(x ** 2)) / noise))


def pesq_score(ref, deg):
    try:
        from pesq import pesq
        return float(pesq(SR, ref, deg, "wb"))
    except Exception:
        return None


def validate_parameters(form):
    if "method_id" not in form or "parameters" not in form:
        raise ValueError("应提交 method_id 和 parameters 字段。")
    if form["method_id"] != METHOD_ID:
        raise ValueError("未知方法，请检查方法 ID。")
    raw = form["parameters"]
    if len(raw) > 2048:
        raise ValueError("参数过长。")
    try:
        values = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("parameters 必须是 JSON 对象。") from None
    if not isinstance(values, dict):
        raise ValueError("parameters 必须是 JSON 对象。")

    mode = values.get("mode", "embed")
    if mode not in ("embed", "extract"):
        raise ValueError("操作只能是 embed 或 extract。")
    attack = values.get("attack", "clean")
    if attack not in ATTACK_OPTIONS:
        raise ValueError("不支持的攻击类型。")
    double = bool(values.get("double_watermark", False))

    payload = values.get("payload", "")
    key = values.get("key", "")
    if mode == "embed":
        payload_t, bits = parse_payload(payload, required=True)
        key_t = parse_key(key)
    else:
        payload_t, bits = parse_payload(payload, required=False)
        key_t = parse_key(key)
        if payload_t is None:
            bits = ""
    return dict(mode=mode, attack=attack, double=double,
                payload_t=payload_t, payload=bits, key=key_t)


def process_audio(raw, params, ckpt):
    y = load_audio_bytes(raw)
    chunks = to_chunks(y)
    gen, info = ensure_model(ckpt)
    t0 = time.time()

    with torch.no_grad():
        outs, wm0, wm1, key0, key1 = [], None, None, params["key"], None
        if params["mode"] == "embed":
            wm0 = params["payload_t"]
            for i in range(chunks.shape[0]):
                xw, _ = gen.encode(chunks[i:i + 1], wm0, key0)
                if params["double"]:
                    if wm1 is None:
                        wm1 = torch.randint(0, 2, (1, 32)).float()
                        key1 = torch.randint(1, 10, (8,)).float()
                    xw, _ = gen.encode(xw, wm1, key1)
                outs.append(xw)
            y_wm = torch.cat(outs, dim=0).reshape(-1).numpy()[:len(y)]

            attack_name = params["attack"]
            attacked = None
            if attack_name != "clean":
                xw_t = torch.from_numpy(y_wm).view(1, -1)
                attacked = apply_attack(xw_t, attack_name, sr=SR).numpy()[0]
            # 用正确 key 对嵌入结果解码，统计 BER（受权重收敛程度限制，见 README 第 8 节）
            eval_signal = attacked if attacked is not None else y_wm
            eval_chunks = to_chunks(eval_signal)
            logits = [gen.decode(eval_chunks[i:i + 1], key0)[0]
                      for i in range(eval_chunks.shape[0])]
            mean = torch.cat(logits, dim=0).mean(dim=0, keepdim=True)
            decoded = "".join(str(int(b > 0.5)) for b in mean[0])
            ber = bit_ber(mean, wm0)

            report = dict(
                mode="embed",
                checkpoint=os.path.basename(ckpt),
                checkpoint_step=info.get("step"),
                sample_rate=SR,
                seconds=round(len(y) / SR, 2),
                chunks=int(chunks.shape[0]),
                payload=params["payload"],
                key=[int(v) for v in key0.tolist()],
                attack=attack_name,
                double_watermark=params["double"],
                snr=round(snr_db(y, y_wm), 2),
                pesq=pesq_score(y, y_wm),
                decoded_bits=decoded,
                ber=round(float(ber), 4),
                elapsed=round(time.time() - t0, 2),
                note="当前随仓库提供的是 CPU 冒烟权重（step=100），解码 BER 接近随机水平，"
                     "指标仅用于验证链路；训练充分权重的结果以官方论文为准。",
            )
            buf = io.BytesIO()
            sf.write(buf, y_wm, SR, format="WAV")
            files = [dict(name="marked.wav", audio=True, label="嵌入水印后的音频",
                          data=buf.getvalue())]
            if attacked is not None:
                abuf = io.BytesIO()
                sf.write(abuf, attacked, SR, format="WAV")
                files.append(dict(name=f"attacked_{attack_name}.wav", audio=True,
                                  label=f"经 {attack_name} 攻击后的音频",
                                  data=abuf.getvalue()))
            report["artifacts"] = [f["name"] for f in files]
            files.append(dict(name="report.json", audio=False, label="水印处理报告",
                              data=json.dumps(report, indent=2, ensure_ascii=False).encode()))
            return report, files

        # extract 模式
        logits = [gen.decode(chunks[i:i + 1], params["key"])[0]
                  for i in range(chunks.shape[0])]
        mean = torch.cat(logits, dim=0).mean(dim=0, keepdim=True)
        decoded = "".join(str(int(b > 0.5)) for b in mean[0])
        report = dict(
            mode="extract",
            checkpoint=os.path.basename(ckpt),
            checkpoint_step=info.get("step"),
            sample_rate=SR,
            seconds=round(len(y) / SR, 2),
            chunks=int(chunks.shape[0]),
            key=[int(v) for v in params["key"].tolist()],
            expected_payload=params["payload"],
            decoded_bits=decoded,
            ber=(round(bit_ber(mean, params["payload_t"]), 4)
                 if params["payload_t"] is not None else None),
            elapsed=round(time.time() - t0, 2),
            note="盲检时不填消息；BER 仅在填写预期消息时给出。当前冒烟权重下 BER 接近随机。",
        )
        files = [dict(name="report.json", audio=False, label="提取结果报告",
                      data=json.dumps(report, indent=2, ensure_ascii=False).encode())]
        return report, files


def create_app(ckpt):
    app = Flask(__name__)
    app.config["CKPT"] = ckpt
    cache = Results()
    api = Blueprint("course", __name__, url_prefix="/api/course")

    @api.before_request
    def check_origin():
        origin = request.headers.get("Origin")
        if origin is not None and origin not in ORIGINS:
            return jsonify(error="请从本站课程页面访问算法服务。"), 403
        if not origin and request.headers.get("Sec-Fetch-Site") == "cross-site":
            return jsonify(error="拒绝来源不明的跨站访问。"), 403

    @api.after_request
    def cors(response):
        origin = request.headers.get("Origin")
        response.vary.add("Origin")
        if origin in ORIGINS:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = "GET, HEAD, POST, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type"
            response.headers["Access-Control-Expose-Headers"] = "Content-Range"
        return response

    @api.get("/info")
    def info():
        gen, info = ensure_model(ckpt)
        return jsonify(ok=True, method=METHOD_ID, device="cpu",
                       checkpoint=os.path.basename(ckpt),
                       source=info.get("source"), step=info.get("step"),
                       params=sum(p.numel() for p in gen.parameters()),
                       note="CPU 冒烟权重，仅用于链路验证。")

    @api.post("/process")
    def process():
        if request.mimetype != "multipart/form-data":
            return jsonify(error="请用 multipart/form-data 提交音频。"), 400
        f = request.files.get("input_file")
        if f is None:
            return jsonify(error="缺少音频文件 input_file。"), 400
        raw = f.read()
        if len(raw) > MAX_AUDIO_MB * 1024 * 1024:
            return jsonify(error=f"音频不能超过 {MAX_AUDIO_MB} MiB。"), 400
        try:
            params = validate_parameters(request.form)
            report, files = process_audio(raw, params, ckpt)
        except FileNotFoundError:
            return jsonify(error="模型权重未放置到本目录 checkpoints/，请先按 README 准备权重。"), 503
        except ValueError as e:
            return jsonify(error=str(e)), 400
        except Exception as e:  # 解码失败等
            return jsonify(error=f"处理失败：{e}"), 400
        message = report["mode"] == "embed" and "水印嵌入完成" or "水印提取完成"
        if report.get("ber") is not None:
            message += f"，BER {report['ber']}"
        return jsonify(message=message + "。", artifacts=cache.put(files))

    @api.get("/results/<key>/<name>")
    def result_file(key, name):
        record = cache.get(key, name)
        if record is None:
            return jsonify(error="结果不存在或已过期。"), 404
        data, mime = record
        return send_file(io.BytesIO(data), mimetype=mime, download_name=name)

    app.register_blueprint(api)
    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "checkpoints", "wake_toy.pt"))
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args()
    app = create_app(args.ckpt)
    print(f"[wake] http://{args.host}:{args.port}  ckpt={args.ckpt}")
    app.run(host=args.host, port=args.port, debug=False, threaded=False)


if __name__ == "__main__":
    main()
