"""Local web interface and API for the course audio redaction baseline."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Lock
from uuid import uuid4

from flask import Flask, Request, Response, jsonify, request, send_from_directory
from waitress import serve
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from audio_carrier import WRAPPER_OVERHEAD, create_carrier, recover_carrier
from audio_privacy import HEADER_SIZE, decode_wav, interval_frames, protect, recover


ROOT = Path(__file__).resolve().parent
WAV_LIMIT = 8 * 1024 * 1024
PACKAGE_LIMIT = WAV_LIMIT + HEADER_SIZE + 16
CARRIER_LIMIT = 2 * WAV_LIMIT + WRAPPER_OVERHEAD
REQUEST_LIMIT = max(WAV_LIMIT + PACKAGE_LIMIT, CARRIER_LIMIT) + 65536
RESPONSE_LIMIT = WAV_LIMIT + PACKAGE_LIMIT + CARRIER_LIMIT + 65536


class MemoryRequest(Request):
    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        return BytesIO()


def uploaded(name, limit):
    file = request.files.get(name)
    if not file or not file.filename:
        raise ValueError("请选择需要处理的文件。")
    data = file.stream.read(limit + 1)
    if not data:
        raise ValueError("文件为空。")
    if len(data) > limit:
        raise RequestEntityTooLarge()
    return data


def protection_response(public, package, carrier=None):
    boundary = uuid4().hex
    files = [("protected", "protected.wav", "audio/wav", public),
             ("package", "recovery.apw", "application/octet-stream", package)]
    if carrier is not None:
        files.append(("carrier", "protected-recoverable.wav", "audio/wav", carrier))

    def parts():
        for field, filename, media_type, data in files:
            yield (f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; '
                   f'filename="{filename}"\r\nContent-Type: {media_type}\r\n\r\n').encode("ascii")
            yield data
            yield b"\r\n"
        yield f"--{boundary}--\r\n".encode("ascii")

    return Response(parts(), content_type=f"multipart/form-data; boundary={boundary}")


def create_app(locator=None):
    app = Flask(__name__, static_folder=str(ROOT / "web"), static_url_path="/assets")
    app.request_class = MemoryRequest
    app.config.update(MAX_CONTENT_LENGTH=REQUEST_LIMIT, MAX_FORM_MEMORY_SIZE=131072,
                      MAX_FORM_PARTS=8, TRUSTED_HOSTS=["127.0.0.1", "localhost"])
    locator_lock = Lock()
    from platform_adapter import ORIGINS, ROUTE, register

    register(app)

    @app.before_request
    def check_origin():
        origin = request.headers.get("Origin")
        if request.path == ROUTE + "/process" and origin in ORIGINS:
            return None
        if request.method == "POST" and origin and origin != request.host_url.rstrip("/"):
            return jsonify(error="此操作只接受当前页面发出的请求。"), 403

    @app.after_request
    def response_headers(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; media-src 'self' blob:; object-src 'none'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(ValueError)
    def invalid_value(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(BadRequest)
    def bad_request(_error):
        return jsonify(error="请求格式无效。"), 400

    @app.errorhandler(RequestEntityTooLarge)
    def request_too_large(_error):
        return jsonify(error="文件过大。原始或普通保护 WAV 上限为 8 MiB。"), 413

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/demo/sample.wav")
    def example():
        return send_from_directory(ROOT / "demo", "sample.wav", mimetype="audio/wav")

    @app.get("/demo/timing")
    def example_interval():
        return send_from_directory(ROOT / "demo", "sample.json", mimetype="application/json")

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", locator_enabled=locator is not None)

    @app.post("/api/protect")
    def protect_endpoint():
        original = uploaded("original", WAV_LIMIT)
        start, end = (request.form.get(name, "").strip() for name in ("start", "end"))
        password = request.form.get("password", "")
        public, package = protect(original, start, end, password)
        carrier = (create_carrier(original, public, start, end, password)
                   if request.form.get("include_carrier") == "1" else None)
        return protection_response(public, package, carrier)

    @app.post("/api/recover")
    def recover_endpoint():
        password = request.form.get("password", "")
        if "carrier" in request.files:
            if "protected" in request.files or "package" in request.files:
                raise ValueError("请选择一种恢复方式。")
            original = recover_carrier(uploaded("carrier", CARRIER_LIMIT), password, WAV_LIMIT)
        else:
            public = uploaded("protected", WAV_LIMIT)
            package = uploaded("package", PACKAGE_LIMIT)
            original = recover(public, package, password)
        return Response(original, mimetype="audio/wav", headers={
            "Content-Disposition": 'attachment; filename="recovered.wav"',
            "X-Audio-SHA256": sha256(original).hexdigest(),
        })

    @app.post("/api/locate")
    def locate_endpoint():
        if locator is None:
            return jsonify(error="此服务以手动区间模式启动。"), 503
        from locate_phrase import match_span, padded_interval, timed_words

        phrase = request.form.get("phrase", "").strip()
        if not phrase or len(phrase) > 120 or not any("a" <= ch <= "z" for ch in phrase.lower()):
            raise ValueError("请输入不超过 120 个字符的英文目标短语。")
        wav = uploaded("original", WAV_LIMIT)
        audio = decode_wav(wav)
        if audio.frames > 30 * audio.rate:
            raise ValueError("自动定位仅支持 30 秒以内的音频。")
        if not locator_lock.acquire(blocking=False):
            return jsonify(error="正在定位另一段音频，请稍后重试。"), 429
        try:
            span = match_span(timed_words(locator, wav), phrase)
        finally:
            locator_lock.release()
        if span["status"] == "located":
            start, end = padded_interval(audio, span, 0)
            interval_frames(audio, start, end)
            span.update(start=start, end=end)
        return jsonify(span)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-dir", type=Path, help="Optional pre-downloaded Whisper tiny.en model directory")
    args = parser.parse_args()
    locator = None
    if args.model_dir:
        from locate_phrase import load_locator

        locator = load_locator(args.model_dir)
    print(f"http://127.0.0.1:{args.port}", flush=True)
    serve(create_app(locator), host="127.0.0.1", port=args.port, threads=2,
          connection_limit=12, channel_timeout=60, max_request_body_size=REQUEST_LIMIT,
          inbuf_overflow=REQUEST_LIMIT + 65536, outbuf_overflow=RESPONSE_LIMIT,
          expose_tracebacks=False, ident="audio-workbench")
