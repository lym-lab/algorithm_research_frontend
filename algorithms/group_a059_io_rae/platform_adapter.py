"""Course platform adapter for A059's audible replacement and recovery."""
from collections import OrderedDict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock
from time import monotonic

from flask import abort, jsonify, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

METHOD_ID = "group_a059_io_rae"
ROUTE = "/api/a059"
ORIGINS = {f"http://{host}:{port}" for host in ("127.0.0.1", "localhost") for port in (5173, 4173)}
INPUT_LIMIT = 8 * 1024 * 1024
CARRIER_LIMIT = 16 * 1024 * 1024
RESULT_LIMIT = 64 * 1024 * 1024
RESULT_SECONDS = 600
DEMO_PASSWORD = "a059-classroom-demo-only"
BASE = Path(__file__).resolve().parent

# Entries are per-request, never persisted, and pruned before access and insertion.
_results = OrderedDict()
_result_bytes = 0
_lock = Lock()


def _prune(now, reserved=0):
    global _result_bytes
    while _results and (next(iter(_results.values()))[0] <= now or _result_bytes + reserved > RESULT_LIMIT):
        _, (_, data, _) = _results.popitem(last=False)
        _result_bytes -= len(data)


def _store(output):
    global _result_bytes
    now = monotonic()
    result = []
    size = sum(len(data) for _, _, _, data in output)
    if size > RESULT_LIMIT:
        raise ValueError("处理结果超过演示容量。")
    with _lock:
        _prune(now, size)
        for kind, label, filename, data in output:
            key = token_urlsafe(24)
            _results[key] = (now + RESULT_SECONDS, data, filename)
            _result_bytes += len(data)
            result.append({"kind": kind, "label": label, "filename": filename,
                           "url": f"{ROUTE}/results/{key}"})
    return result


def _get_file(name, limit, required=True):
    entry = request.files.get(name)
    if entry is None:
        if required:
            raise ValueError("请选择待处理的音频。")
        return None
    data = entry.stream.read(limit + 1)
    if not data:
        raise ValueError("上传的音频为空。")
    if len(data) > limit:
        raise RequestEntityTooLarge()
    return data


def _process(parameters):
    from audio_privacy import decode_wav, interval_frames
    from bonus_flac import pack, recover
    from spoken_alias import replace, unpack

    mode = parameters.get("mode", "protect")
    wav = _get_file("audio", INPUT_LIMIT if mode == "protect" else CARRIER_LIMIT)
    if mode == "recover":
        restored = recover(wav, DEMO_PASSWORD)
        digest = json.dumps({"sha256": sha256(restored).hexdigest(), "bytes": len(restored)}).encode()
        return "恢复完成，可与原始 WAV 的 SHA-256 对照。", [
            ("audio", "恢复的原始音频", "restored.wav", restored),
            ("json", "恢复校验", "recovery.json", digest),
        ]
    if mode != "protect":
        raise ValueError("请选择保护或恢复模式。")
    start, end = parameters.get("start"), parameters.get("end")
    if type(start) not in (float, int) or type(end) not in (float, int):
        raise ValueError("起止时间应为秒数。")
    start, end = (f"{value:.6f}" for value in (start, end))
    interval_frames(decode_wav(wav), start, end)
    alias = (BASE / "evaluation/real_ranked/8463-294828-0023.wav").read_bytes()
    carrier, _ = replace(wav, alias, start, end, DEMO_PASSWORD, predictive=True)
    public, _ = unpack(carrier)
    return "替换完成。试听 WAV，下载 FLAC 后可切换到恢复模式。", [
        ("audio", "保护后的语音", "protected.wav", public),
        ("audio", "单文件恢复载体", "recoverable.flac", pack(carrier)),
    ]


def register(app):
    @app.after_request
    def cors(response):
        if request.path.startswith(ROUTE + "/"):
            origin = request.headers.get("Origin")
            if origin in ORIGINS:
                response.headers["Access-Control-Allow-Origin"] = origin
                response.vary.add("Origin")
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.post(ROUTE + "/process")
    def process():
        origin = request.headers.get("Origin")
        if origin and origin not in ORIGINS:
            return jsonify(error="请使用本课程平台的本地地址。"), 403
        try:
            if request.form.get("method_id") != METHOD_ID:
                raise ValueError("方法标识不匹配。")
            parameters = json.loads(request.form.get("parameters", "{}"))
            if not isinstance(parameters, dict) or set(parameters) - {"mode", "start", "end"}:
                raise ValueError("方法参数格式错误。")
            message, output = _process(parameters)
            return jsonify(message=message, artifacts=_store(output))
        except (ValueError, ArithmeticError) as error:
            return jsonify(error=str(error) or "音频或参数无效。"), 400
        except RequestEntityTooLarge:
            return jsonify(error="文件超过本方法允许的大小。"), 413

    @app.get(ROUTE + "/results/<key>")
    def result(key):
        with _lock:
            _prune(monotonic())
            entry = _results.get(key)
        if entry is None:
            abort(404)
        _, data, filename = entry
        mime_type = {"wav": "audio/wav", "flac": "audio/flac", "json": "application/json"}[filename.rsplit(".", 1)[-1]]
        return send_file(BytesIO(data), mimetype=mime_type, download_name=filename, conditional=True)
