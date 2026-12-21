"""Non-container CPU deployment, usable with or without a reverse proxy."""
from __future__ import annotations

import argparse
import logging
from importlib.util import find_spec
import os
from pathlib import Path
from urllib.parse import urlsplit

from flask import abort, jsonify, send_from_directory
from waitress import serve

from service import TRANSPORT_LIMIT, create_app


def normalize_allowed(values):
    output=[]
    for value in values:
        value=value.strip()
        if not value:
            continue
        url=urlsplit(value)
        if (url.scheme not in ("http","https") or not url.hostname or url.username is not None
                or url.password is not None or url.path or url.query or url.fragment):
            raise ValueError(f"Expected complete origin without path: {value}")
        output.append(value)
    return output


def create_release_app(frontend=None, origins=()):
    app=create_app(allowed_origins=normalize_allowed(origins))
    if frontend is not None:
        frontend=Path(frontend).resolve()
        if not (frontend/"index.html").is_file():
            raise FileNotFoundError("The supplied frontend directory has no built index.html.")

        @app.get("/")
        @app.get("/<path:asset>")
        def static_asset(asset=""):
            if asset.startswith(("api/","healthz/","readyz/")):
                abort(404)
            return send_from_directory(frontend,asset or "index.html")

    @app.get("/readyz")
    def readiness():
        checkpoint=os.environ.get("A046_CHECKPOINT_PATH")
        lite = bool(checkpoint and Path(checkpoint).is_file() and find_spec("discretewm_lite") is not None)
        return jsonify(cpu="ready",lite="configured_unverified" if lite else "unavailable",frontend=frontend is not None)

    @app.after_request
    def privacy(response):
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["Referrer-Policy"]="no-referrer"
        return response
    return app


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frontend",type=Path)
    p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--port",type=int,default=8000)
    a=p.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    app=create_release_app(a.frontend,os.getenv("A046_ALLOWED_ORIGINS","").split(","))
    serve(app,host=a.host,port=a.port,threads=4,max_request_body_size=TRANSPORT_LIMIT,
          connection_limit=64,channel_timeout=30,cleanup_interval=10)

if __name__=="__main__":
    main()
