"""在一个受限的站点上运行课程前端和两项语音服务。"""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from flask import Flask, abort, jsonify, request, send_from_directory
from waitress import serve
from werkzeug.exceptions import RequestEntityTooLarge

import assets
import course_api
from app import DEVICE, LabRequest, app as lab, infer, local_only, missing, too_large

ROOT = Path(__file__).resolve().parent / "dist"
LOCAL = "http://127.0.0.1:18765"


def configure(origin):
    address = urlsplit(origin)
    if (not address.hostname or address.username is not None or address.password is not None
            or address.path or address.query or address.fragment
            or origin != f"{address.scheme}://{address.netloc}"
            or any(c.isspace() or c in "\\*%" for c in origin)):
        raise ValueError("LAB_ORIGIN 只能包含协议、站点主机和可选端口。")
    if origin != LOCAL and address.scheme != "https":
        raise ValueError("远程站点须使用 HTTPS。")
    if address.port == 0:
        raise ValueError("端口无效。")
    site = Flask("speech_course", static_folder=None)
    site.request_class = LabRequest
    site.config["MAX_CONTENT_LENGTH"] = lab.config["MAX_CONTENT_LENGTH"]
    site.json.ensure_ascii = False
    site.register_error_handler(RequestEntityTooLarge, too_large)
    course_api.ORIGINS = frozenset([origin])
    course_api.attach(site, infer)

    # 两个地址均来自部署时确定的同一站点，不用请求头拼接接口地址。
    methods = {}
    for mid in (course_api.LATENT, course_api.PRIVATE):
        path = f"methods/{mid}.json"
        method = json.loads((ROOT / path).read_text(encoding="utf-8"))
        if method["id"] != mid or method["adapter"]["type"] != "http":
            raise ValueError(f"方法配置不匹配 {mid}")
        method["adapter"]["endpoint"] = origin + "/api/course/process"
        method["runtime"] = "服务端 Python · " + DEVICE.type.upper()
        method["description"] += " 运行时音频将发送至当前站点的推理服务。"
        methods[path] = method
    files = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
             if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT)}
    if not {"index.html", "methods/index.json", *methods}.issubset(files):
        raise RuntimeError("课程页面不完整。")

    @site.before_request
    def check_site():
        if request.path == "/healthz" and request.host == urlsplit(LOCAL).netloc:
            return
        if request.host.lower() != address.netloc.lower():
            abort(400)

    @site.after_request
    def headers(response):
        response = local_only(response)
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if request.path.startswith("/methods/") or request.path in ("/", "/index.html", "/healthz"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @site.get("/healthz")
    def health():
        ready = not missing()
        return jsonify(ready=ready, device=DEVICE.type.upper()), 200 if ready else 503

    @site.get("/", defaults={"filename": "index.html"})
    @site.get("/<path:filename>")
    def static_content(filename):
        if filename not in files:
            abort(404)
        if filename in methods:
            return jsonify(methods[filename])
        return send_from_directory(ROOT, filename, conditional=True)

    return site


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--container", action="store_true", help="仅供容器网络使用")
    opts = cli.parse_args()
    assets.check()
    service = configure(os.getenv("LAB_ORIGIN", LOCAL))
    serve(service, host="0.0.0.0" if opts.container else "127.0.0.1", port=18765,
          threads=4, max_request_body_size=13*1024*1024, inbuf_overflow=14*1024*1024,
          connection_limit=16, expose_tracebacks=False)
