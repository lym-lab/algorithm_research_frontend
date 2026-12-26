"""Loopback-only HTTP adapter for the course platform."""

from io import BytesIO
import json
import secrets
from threading import BoundedSemaphore, Lock, Thread
from time import monotonic, sleep

from flask import Flask, jsonify, request, send_file, url_for
from werkzeug.exceptions import HTTPException

from fireflywm.pipeline import InputError, MAX_BYTES, process_wav, validate_parameters

METHOD_ID = "group_n037_firefly_audio"
ORIGINS = {f"http://{host}:{port}" for host in ("localhost", "127.0.0.1") for port in (5173, 4173, 8000)}
ARTIFACTS = {
    "watermarked.wav": ("audio", "audio/wav", "带水印的语音"),
    "watermark.png": ("image", "image/png", "原始水印（左）与提取结果（右）"),
    "report.json": ("json", "application/json", "提取指标与 20 代优化记录"),
}
TTL = 15 * 60
CAPACITY = 16
app = Flask(__name__, static_folder=None)
app.config.update(MAX_CONTENT_LENGTH=MAX_BYTES + 65536, MAX_FORM_MEMORY_SIZE=128 * 1024,
                  MAX_FORM_PARTS=3, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
app.json.ensure_ascii = False
slots = BoundedSemaphore(2)
cache_lock = Lock()
results = {}


def prune():
    """Requires cache_lock. A read never prolongs a result's lifetime."""
    for job, (deadline, _) in list(results.items()):
        if deadline <= monotonic():
            del results[job]


def cleanup_loop():
    while True:
        sleep(30)
        with cache_lock:
            prune()


@app.before_request
def check_origin():
    if request.origin is not None and request.origin not in ORIGINS:
        return jsonify(error="请从本机的课程平台访问该服务。"), 403


@app.after_request
def response_headers(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.vary.add("Origin")
    if request.origin in ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = request.origin
        response.headers["Access-Control-Allow-Methods"] = "POST, GET, HEAD, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Range"
        response.headers["Access-Control-Expose-Headers"] = "Content-Range, Accept-Ranges"
    return response


@app.errorhandler(HTTPException)
def http_error(exc):
    message = {400: "请求格式有误。", 404: "地址无效或结果已过期，请重新处理。",
               405: "请求方法不支持。", 413: "请求过大或字段过多，音频上限为 4 MB。",
               416: "请求的音频范围无效。", 500: "算法处理异常，请检查服务日志。"}
    return jsonify(error=message.get(exc.code, "请求无法处理。")), exc.code


@app.errorhandler(InputError)
def input_error(exc):
    return jsonify(error=str(exc)), 422


@app.get("/health")
def health():
    return jsonify(status="ok", method_id=METHOD_ID)


@app.post("/process")
def process():
    if request.mimetype != "multipart/form-data":
        return jsonify(error="请用 multipart/form-data 上传 WAV 文件。"), 415
    if not slots.acquire(blocking=False):
        return jsonify(error="当前已有两个处理任务，请稍后重试。"), 429
    try:
        if request.form.getlist("method_id") != [METHOD_ID]:
            raise InputError("方法 ID 与语音水印服务不一致。")
        if set(request.form) != {"method_id", "parameters"} or len(request.form.getlist("parameters")) != 1:
            raise InputError("请提供唯一的 parameters 参数对象。")
        try:
            params = json.loads(request.form["parameters"])
        except (ValueError, RecursionError) as exc:
            raise InputError("parameters 必须是合法的 JSON 对象。") from exc
        validate_parameters(params)
        if set(request.files) != {"input_file"} or len(request.files.getlist("input_file")) != 1:
            raise InputError("请上传一个名为 input_file 的 WAV 文件。")
        # Do not persist filenames, uploads or detection keys.
        data = request.files["input_file"].read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            return jsonify(error="WAV 文件不能超过 4 MB。"), 413
        files, report = process_wav(data, **params)
        job = secrets.token_hex(16)
        with cache_lock:
            prune()
            if len(results) >= CAPACITY:
                del results[next(iter(results))]
            results[job] = (monotonic() + TTL, files)
    finally:
        slots.release()

    message = (f"α = {report['alpha']:.6g} · SNR {report['snr_db']:.2f} dB · "
               f"BER {report['ber_percent']:.2f}% · NC {report['nc']:.4f}。"
               f"正确恢复 {report['correct_bits']} / {report['payload_bits']} 位。")
    if not report["bch_success"]:
        message += "BCH 纠错失败，显示接收到的系统位。"
    message += "提取可能出现假阳性。请在 15 分钟内下载结果。"
    return jsonify(message=message, artifacts=[
        dict(kind=kind, label=label, filename=name, url=url_for("artifact", job=job, name=name))
        for name, (kind, _, label) in ARTIFACTS.items()
    ])


@app.get("/files/<job>/<name>")
def artifact(job, name):
    with cache_lock:
        prune()
        if job not in results or name not in ARTIFACTS:
            return jsonify(error="结果不存在、已被清理或已过期，请重新处理。"), 404
        data = results[job][1][name]
    return send_file(BytesIO(data), mimetype=ARTIFACTS[name][1], download_name=name, conditional=True)


if __name__ == "__main__":
    Thread(target=cleanup_loop, daemon=True).start()
    app.run(host="127.0.0.1", port=8000, threaded=True, debug=False, use_reloader=False)
