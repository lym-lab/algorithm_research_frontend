"""课程平台专用 multipart 接口。模型与单机实验台共用，结果只短暂保存在内存。"""
import base64
from collections import OrderedDict
from io import BytesIO
import json
import secrets
from threading import Lock, Timer
import time

from flask import Blueprint, jsonify, request, send_file

LATENT = "speech_latent_watermark"
PRIVATE = "speech_privacy_porcupine"
ORIGINS = frozenset(f"http://{host}:{port}" for host in ("127.0.0.1", "localhost")
                    for port in (5173, 4173))


class Results:
    """每次请求独立存储。无磁盘写入，过期和容量淘汰都以整批为单位。"""
    def __init__(self, seconds=900, capacity=16):
        self.seconds = seconds
        self.capacity = capacity
        self.entries = OrderedDict()
        self.mutex = Lock()

    def expire(self, key):
        with self.mutex:
            self.entries.pop(key, None)

    def put(self, files):
        key = secrets.token_urlsafe(24)
        content, artifacts = {}, []
        for f in files:
            # 名称和数据只取自算法生成的文件，上传文件名不参与 URL 和路径构造。
            name = f["name"]
            mime, kind = ("audio/wav", "audio") if f["audio"] else ("application/json", "json")
            content[name] = (base64.b64decode(f["url"].split(",", 1)[1], validate=True), mime)
            artifacts.append(dict(kind=kind, filename=name, label=f["label"],
                                  url=f"/api/course/results/{key}/{name}"))
        timer = Timer(self.seconds, self.expire, (key,))
        timer.daemon = True
        with self.mutex:
            if len(self.entries) >= self.capacity:
                _, (_, _, previous) = self.entries.popitem(last=False)
                previous.cancel()
            self.entries[key] = (time.monotonic()+self.seconds, content, timer)
        timer.start()
        return artifacts

    def get(self, key, name):
        with self.mutex:
            record = self.entries.get(key)
            if not record or time.monotonic() >= record[0]:
                return None
            return record[1].get(name)


def parameters(form):
    if set(form) != {"method_id", "parameters"} or any(len(form.getlist(k)) != 1 for k in form):
        raise ValueError("应各提交一个 method_id 和 parameters 字段。")
    method = form["method_id"]
    if method not in (LATENT, PRIVATE):
        raise ValueError("未知方法，请检查方法 ID。")
    raw = form["parameters"]
    if len(raw) > 2048:
        raise ValueError("参数过长。")
    try:
        values = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError("parameters 必须是 JSON 对象。") from None
    if not isinstance(values, dict) or any(not isinstance(v, str) for v in values.values()):
        raise ValueError("请按页面选项提交参数，字段值均为字符串。")
    required = {"mode", "attack"} if method == LATENT else {"depth"}
    allowed = required | ({"bits"} if method == LATENT else set())
    if not required <= values.keys() <= allowed:
        raise ValueError("缺少必填参数或包含多余字段，请按方法配置重新提交。")
    if method == LATENT and "bits" in values:
        if len(values["bits"]) > 16 or values["bits"].strip() != values["bits"]:
            raise ValueError("消息只接受 16 位二进制数字。")
    return dict(values, method="latent" if method == LATENT else "porcupine")


def attach(app, infer):
    api = Blueprint("course", __name__, url_prefix="/api/course")
    cache = Results()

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
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, Range"
            response.headers["Access-Control-Expose-Headers"] = "Content-Range, Accept-Ranges"
        return response

    def answer(result, files):
        message = result["summary"]
        if result["method"] == "latent":
            message += f"。检出分数 {result['score']:.4f}"
            if result["detected"]:
                message += f"，读回 {result['decoded_bits']}"
        else:
            message += f"。归一化索引 {result['index']}，普通 VQ 索引 {result['vq_index']}"
        return jsonify(message=message+"。", artifacts=cache.put(files))

    @api.post("/process")
    def process():
        if request.mimetype != "multipart/form-data":
            return jsonify(error="请用 multipart/form-data 提交音频。"), 400
        try:
            form = parameters(request.form)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        if set(request.files) != {"input_file"} or len(request.files.getlist("input_file")) != 1:
            return jsonify(error="请上传一条音频，字段名为 input_file。"), 400
        return infer(request.files["input_file"], form, answer)

    @api.get("/results/<key>/<name>")
    def download(key, name):
        item = cache.get(key, name)
        if item is None:
            return jsonify(error="结果不存在或已过期，请重新运行。"), 404
        raw, mime = item
        return send_file(BytesIO(raw), mimetype=mime, download_name=name,
                         conditional=True, etag=False, max_age=0)

    app.register_blueprint(api)
