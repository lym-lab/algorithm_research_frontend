# -*- coding: utf-8 -*-
"""论文讲解 · 成品模型（F0 合成说话人匿名化）配套服务。

同一个端口上同时提供：
  1) 静态资源：托管仓库 public/（方法配置 GET /methods/<id>.json、样例 GET /samples/...）
  2) 算法接口：POST /process   multipart 字段 audio + parameters(JSON: seed, pitch_strength)
  3) 结果文件：GET  /files/<文件名>（匿名化 wav 与 JSON 报告）
  4) 健康检查：GET  /health

模型链路（VPC2024 B6 基模组件全部冻结，只训练一个逐帧 F0 回归器 FrameF0）：
  源语音
   ├─ B6 ASR-BN（bn_tdnnf_600h_vq_64）VQ 量化之前的 256 维瓶颈特征（20 ms/帧，逐维标准化）
   │    + 目标说话人 247 维 one-hot -> FrameF0 -> 每 10 ms 帧的 F0 与清浊 -> 平滑后处理
   ├─ 目标说话人：按 seed 从 SA HiFi-GAN 的 247 人池随机选（同一 seed 结果可复现）
   └─ 冻结 B6 HiFi-GAN（hifigan_bn_tdnnf_600h_vq_48_v1）：预测 F0 + 同一 ASR-BN（经 VQ）
        + 目标说话人 one-hot -> 匿名化波形
"""
import json
import mimetypes
import os
import re
import sys
import tempfile
import traceback
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))            # algorithms/server
ALGO_ROOT = os.path.dirname(HERE)                             # algorithms/
REPO_ROOT = os.path.dirname(ALGO_ROOT)                        # 仓库根目录
PKG = os.path.join(ALGO_ROOT, "group_lcxzhy_f0_anonymization")    # F0 推理包（代码 + 权重）
DIST = os.path.join(REPO_ROOT, "public")                      # 平台静态资源（方法配置与样例）
OUT_DIR = os.path.join(HERE, "server_outputs")                # 运行结果（wav/json）

if PKG not in sys.path:
    sys.path.insert(0, PKG)

MODEL_TAG = "pre-VQ 256 + one-hot 247（f0_regressor_prevq.pt，VDA 93.09 / GPE 23.81 / FPE 19.65）"
METHOD_ID = "group_lcxzhy_f0_anonymization"
T8_METHOD_ID = "t8_speaker_anonymization"
T8_MODEL_TAG = "T8（HLTCOE/JHU）复现：kNN-VC / Whisper-VITS / Admixture p=0.4 + 自训 WavLMConv base/adv/adv_disc"

_ENGINE = {}


# --------------------------------------------------------------------------- #
# 算法处理
# --------------------------------------------------------------------------- #
def _get_engine():
    if "eng" not in _ENGINE:
        import torch
        from f0anon.pipeline import get_engine
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _ENGINE["dev"] = dev
        _ENGINE["eng"] = get_engine(dev)
        print("[model] F0 回归器已加载，device=%s" % dev, flush=True)
    return _ENGINE["eng"], _ENGINE["dev"]


def handle_process(audio_bytes, parameters, out_dir, files_base_url):
    """核心处理函数：前端上传的音频字节 + 参数 -> (artifacts, message, report)。"""
    import numpy as np
    import soundfile as sf
    from f0anon.features import read_wav
    from f0anon.pipeline import anonymize

    os.makedirs(out_dir, exist_ok=True)
    # 上传临时文件直接写在本服务输出目录，不使用系统 Temp
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=out_dir) as tf:
        tf.write(audio_bytes)
        tmp = tf.name
    try:
        w = read_wav(tmp)          # 自动转单声道 + 重采样 16 kHz
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    if len(w) < 8000:
        raise ValueError("音频太短（至少 0.5 秒）")
    if len(w) > 180 * 16000:
        raise ValueError("音频过长（最多 180 秒），请截取片段后重试")

    seed = int(parameters.get("seed", 42))
    strength = float(parameters.get("pitch_strength", 1.0))
    strength = min(1.0, max(0.05, strength))

    eng, dev = _get_engine()
    audio, rep = anonymize(w, eng, dev, seed=seed, strength=strength)

    run = uuid.uuid4().hex[:8]
    wav_name = "anonymized_%s.wav" % run
    rep_name = "report_%s.json" % run
    sf.write(os.path.join(out_dir, wav_name), audio, 16000, subtype="PCM_16")

    report = {
        "method": METHOD_ID,
        "model": MODEL_TAG,
        **rep,
    }
    report["note"] = ("BN = VPC2024 B6 ASR-BN（bn_tdnnf_600h_vq_64）VQ 量化前 256 维瓶颈，"
                      "逐维全局标准化；F0 条件 = 目标说话人 247 维 one-hot；F0 标签 = YAAPT；"
                      "声码器 = 冻结 B6 HiFi-GAN（hifigan_bn_tdnnf_600h_vq_48_v1）；"
                      "目标说话人 = SA HiFi-GAN 247 人池按 seed 随机选取。")
    rep_path = os.path.join(out_dir, rep_name)
    with open(rep_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    base = files_base_url.rstrip("/")
    artifacts = [
        {"kind": "audio", "label": "匿名化语音（F0 合成匿名化）", "filename": wav_name,
         "url": "%s/%s" % (base, wav_name)},
        {"kind": "json", "label": "匿名化报告（F0 / 清浊 / 说话人余弦）", "filename": rep_name,
         "url": "%s/%s" % (base, rep_name)},
    ]
    msg = ("已完成 F0 合成说话人匿名化：源 F0 中位 %.1f Hz → 输出 %.1f Hz，回归器预测 %.1f Hz；"
           "目标说话人 #%d（%s / 池 %d 人）；清浊音一致率 %.1f%%；源/匿名说话人余弦相似度 %.3f。") % (
        rep["f0_src_median_hz"], rep["f0_anon_median_hz"], rep["f0_regressor_pred_median_hz"],
        rep["speaker_pool_index"], rep["speaker_pool_name"], rep["speaker_pool_size"],
        rep["voiced_acc_pct"], rep["speaker_cos_src_anon"])
    return artifacts, msg, report


# --------------------------------------------------------------------------- #
# T8 算法处理（论文复现：kNN-VC / Whisper-VITS / Admixture / WavLMConv）
# --------------------------------------------------------------------------- #
def handle_process_t8(audio_bytes, parameters, out_dir, files_base_url):
    import soundfile as sf
    from f0anon.features import read_wav
    t8_dir = os.path.join(ALGO_ROOT, "t8_speaker_anonymization")
    if t8_dir not in sys.path:
        sys.path.insert(0, t8_dir)
    import engine as t8_engine

    os.makedirs(out_dir, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False, dir=out_dir) as tf:
        tf.write(audio_bytes)
        tmp = tf.name
    try:
        w = read_wav(tmp)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    if len(w) < 8000:
        raise ValueError("音频太短（至少 0.5 秒）")
    if len(w) > 180 * 16000:
        raise ValueError("音频过长（最多 180 秒），请截取片段后重试")

    system = str(parameters.get("system", "admix") or "admix").strip()
    if system not in t8_engine.SYSTEMS:
        raise ValueError("未知 system：%s；可选：%s" % (system, ", ".join(t8_engine.SYSTEMS)))
    seed = int(parameters.get("seed", 42))

    audio, rep = t8_engine.anonymize(w, system=system, seed=seed, tmp_dir=out_dir)

    run = uuid.uuid4().hex[:8]
    wav_name = "t8_anonymized_%s.wav" % run
    rep_name = "t8_report_%s.json" % run
    sf.write(os.path.join(out_dir, wav_name), audio, 16000, subtype="PCM_16")

    report = {
        "method": T8_METHOD_ID,
        "model": T8_MODEL_TAG,
        "src_duration_s": round(len(w) / 16000.0, 2),
        "out_duration_s": round(len(audio) / 16000.0, 2),
        **rep,
    }
    report["note"] = ("T8 论文里目标说话人与 Admixture 分支按每句 utt id 的 md5 随机抽取；上传文件没有 utt id，"
                      "本页面用 seed 代替（同输入同 seed 结果可复现）。kNN-VC / WavLMConv 的目标池为 LibriTTS "
                      "245 人（论文用 VoxCeleb 5 分钟级参考）；EER 为 lazy asv_orig 口径，与论文官方半知情 EER 不可直接比。")
    rep_path = os.path.join(out_dir, rep_name)
    with open(rep_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    base = files_base_url.rstrip("/")
    artifacts = [
        {"kind": "audio", "label": "匿名化语音（%s）" % rep.get("system_label", "T8"), "filename": wav_name,
         "url": "%s/%s" % (base, wav_name)},
        {"kind": "json", "label": "匿名化报告（T8 JSON）", "filename": rep_name,
         "url": "%s/%s" % (base, rep_name)},
    ]
    if rep.get("system") == "admix":
        msg = "已完成 T8 Admixture p=0.4：seed=%d 走 %s 分支；输出 %.2f 秒。" % (
            seed, rep.get("branch", ""), report["out_duration_s"])
    elif rep.get("system") == "tts":
        msg = "已完成 T8 Whisper-VITS：转写 %d 词，音色 #%d，输出 %.2f 秒。" % (
            len(rep.get("text", "").split()), rep.get("vits_voice", -1), report["out_duration_s"])
    elif rep.get("system") == "knn":
        msg = "已完成 T8 kNN-VC：目标说话人池 #%d，输出 %.2f 秒。" % (
            rep.get("target_pool_index", -1), report["out_duration_s"])
    else:
        msg = "已完成 %s：输出 %.2f 秒。" % (rep.get("system_label", "T8"), report["out_duration_s"])
    return artifacts, msg, report


# --------------------------------------------------------------------------- #
# HTTP 服务
# --------------------------------------------------------------------------- #
def parse_multipart(content_type, body):
    """极简 multipart/form-data 解析（支持单文件字段与普通字段）。返回 (fields, files)."""
    m = re.search(r"boundary=([^;]+)", content_type or "")
    if not m:
        raise ValueError("缺少 multipart boundary")
    boundary = m.group(1).strip('"').encode()
    parts = body.split(b"--" + boundary)
    fields, files = {}, {}
    for part in parts:
        if part.strip() in (b"", b"--"):
            continue
        if b"\r\n\r\n" not in part:
            continue
        head, data = part.split(b"\r\n\r\n", 1)
        if data.endswith(b"\r\n"):
            data = data[:-2]
        head_text = head.decode("utf-8", "ignore")
        nm = re.search(r'name="([^"]+)"', head_text)
        if not nm:
            continue
        name = nm.group(1)
        fn = re.search(r'filename="([^"]*)"', head_text)
        if fn:
            files[name] = {"filename": fn.group(1), "data": data, "content_type": head_text}
        else:
            fields[name] = data.decode("utf-8", "ignore")
    return fields, files


class Handler(BaseHTTPRequestHandler):
    server_version = "PaperAnon-Demo/2.0"

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, code, data, ctype, cache="no-cache"):
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if cache:
            self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(parsed.path)

        if path == "/health":
            return self._json(200, {"status": "ok", "methods": [METHOD_ID, T8_METHOD_ID],
                                    "method": METHOD_ID, "model": MODEL_TAG, "t8_model": T8_MODEL_TAG})

        if path.startswith("/files/"):
            rel = path[len("/files/"):].replace("\\", "/").lstrip("/")
            out_root = os.path.normpath(OUT_DIR)
            full = os.path.normpath(os.path.join(out_root, rel))
            if not full.startswith(out_root) or not os.path.isfile(full):
                return self._json(404, {"error": "文件不存在"})
            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            if full.endswith(".json"):
                ctype = "application/json; charset=utf-8"
            elif full.endswith(".wav"):
                ctype = "audio/wav"
            with open(full, "rb") as fh:
                data = fh.read()
            return self._bytes(200, data, ctype)

        # 方法清单：动态把接口地址改写成当前服务的 Host/端口（换端口也能直接跑）
        if path in ("/methods/%s.json" % METHOD_ID, "/methods/%s.json" % T8_METHOD_ID):
            name = os.path.basename(path)
            mp = os.path.join(DIST, "methods", name)
            if not os.path.isfile(mp):
                return self._json(404, {"error": "方法配置不存在"})
            with open(mp, encoding="utf-8") as fh:
                obj = json.load(fh)
            host = self.headers.get("Host", "127.0.0.1:%d" % self.server.server_port)
            ep = "/process" if name == "%s.json" % METHOD_ID else "/process_t8"
            obj.setdefault("adapter", {})["endpoint"] = "http://%s%s" % (host, ep)
            return self._json(200, obj)

        # 静态前端
        if path in ("", "/"):
            path = "/index.html"
        dist_root = os.path.normpath(DIST)
        full = os.path.normpath(os.path.join(dist_root, path.lstrip("/")))
        if not full.startswith(dist_root) or not os.path.isfile(full):
            return self._json(404, {"error": "not found: %s" % path})
        ext = os.path.splitext(full)[1].lower()
        ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8",
                 ".svg": "image/svg+xml", ".wav": "audio/wav", ".png": "image/png",
                 ".ico": "image/x-icon"}.get(ext) or mimetypes.guess_type(full)[0] or "application/octet-stream"
        with open(full, "rb") as fh:
            data = fh.read()
        cache = "no-cache" if ext in (".html", ".json") else "public, max-age=3600"
        return self._bytes(200, data, ctype, cache=cache)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path not in ("/process", "/process_t8", "/"):
            return self._json(404, {"error": "not found"})
        is_t8 = parsed.path == "/process_t8"
        try:
            length = int(self.headers.get("Content-Length", "0"))
            ctype = self.headers.get("Content-Type", "")
            body = self.rfile.read(length) if length > 0 else b""
            fields, files = parse_multipart(ctype, body)
            if "audio" not in files:
                return self._json(400, {"error": "缺少音频文件字段 audio"})
            raw = fields.get("parameters", "{}")
            try:
                params = json.loads(raw) if raw.strip() else {}
            except Exception:
                return self._json(400, {"error": "parameters 不是合法 JSON"})
            if not isinstance(params, dict):
                return self._json(400, {"error": "parameters 应为 JSON 对象"})
            try:
                if "seed" in params and params["seed"] is not None:
                    params["seed"] = int(params["seed"])
                if "pitch_strength" in params and params["pitch_strength"] is not None:
                    params["pitch_strength"] = float(params["pitch_strength"])
            except (TypeError, ValueError):
                return self._json(400, {"error": "参数格式错误：seed 需为整数，pitch_strength 需为数字"})
            host = self.headers.get("Host", "127.0.0.1:%d" % self.server.server_port)
            base = "http://%s/files" % host
            if is_t8:
                params.setdefault("system", "admix")
                artifacts, message, report = handle_process_t8(files["audio"]["data"], params, OUT_DIR, base)
            else:
                artifacts, message, report = handle_process(files["audio"]["data"], params, OUT_DIR, base)
            return self._json(200, {"message": message, "artifacts": artifacts})
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        except Exception as e:  # noqa
            traceback.print_exc()
            return self._json(500, {"error": "算法处理失败: %s" % str(e)[:300]})

    def log_message(self, fmt, *args):
        sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))


def create_server(host="127.0.0.1", port=8765):
    os.makedirs(OUT_DIR, exist_ok=True)
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv
