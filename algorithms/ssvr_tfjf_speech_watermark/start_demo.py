# -*- coding: utf-8 -*-
"""Start the demo server (cross-platform entry point).

    python start_demo.py                    # http://127.0.0.1:8000/
    python start_demo.py --port 8001
    python start_demo.py --host 0.0.0.0 --no-browser   # e.g. on the cloud ECS

If the requested port is busy the next free port is used automatically and the
real URL is printed.
"""

from __future__ import annotations

import argparse
import socket
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _free_port(preferred: int) -> int:
    for port in [preferred] + [preferred + k for k in range(1, 20)]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("no free port found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    port = _free_port(args.port)
    url = f"http://{args.host}:{port}/"
    print(f"[demo] starting on {url}   (Ctrl+C to stop)")
    print("[demo] 页面提供：① 水印嵌入  ② 水印检测  ③ 攻击仿真  ④ 方法与参数  ⚡ 一键演示")

    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    import uvicorn

    uvicorn.run("app.server:app", app_dir=str(ROOT), host=args.host, port=port)


if __name__ == "__main__":
    main()
