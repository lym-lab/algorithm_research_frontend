"""``python -m backend`` - run the service with an explicit exposure guard.

This round is SSH-tunnel only: nothing may listen on a routable address without
a deliberate opt-in, because the endpoint is unauthenticated and can run
arbitrary audio through a model slot that is the machine's scarce resource.
"""
from __future__ import annotations

import argparse
import os
import sys

LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backend")
    ap.add_argument("--host", default=os.environ.get("A045_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("A045_PORT", "8100")))
    ap.add_argument("--pipeline", default=os.environ.get("A045_PIPELINE", "real"),
                    choices=("real", "stub"))
    ap.add_argument("--log-level", default="info")
    args = ap.parse_args(argv)

    if args.host not in LOOPBACK:
        if args.pipeline == "stub":
            print("拒绝启动：stub 管线不得绑定到非回环地址。", file=sys.stderr)
            return 2
        if os.environ.get("A045_ALLOW_PUBLIC") != "1":
            print(f"拒绝启动：{args.host} 是可路由地址，而接口无鉴权。\n"
                  "本轮只做 SSH 端口转发验证；确认已完成反代/TLS/访问控制后，"
                  "再设 A045_ALLOW_PUBLIC=1 显式放行。", file=sys.stderr)
            return 2
        print(f"警告：正在对外监听 {args.host}:{args.port}（A045_ALLOW_PUBLIC=1）。",
              file=sys.stderr)

    import uvicorn
    os.environ["A045_PIPELINE"] = args.pipeline
    return uvicorn.run("backend.app:create_app", factory=True, host=args.host,
                       port=args.port, log_level=args.log_level, workers=1)


if __name__ == "__main__":
    raise SystemExit(main())
