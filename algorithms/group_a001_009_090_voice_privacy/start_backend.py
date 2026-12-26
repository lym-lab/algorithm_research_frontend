#!/usr/bin/env python3
"""Unified launcher for Group A001-009-090 voice privacy backend service.

Run either from the repository root:
    python algorithms/group_a001_009_090_voice_privacy/start_backend.py
or from inside algorithms/group_a001_009_090_voice_privacy/:
    python start_backend.py --device cpu --port 8000
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Group A001-009-090 Voice Privacy API service")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1; use 0.0.0.0 for cloud ECS)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--device", default=os.environ.get("E2E_DEVICE", "auto"), help="Inference device: auto | cpu | cuda")
    parser.add_argument("--offline", action="store_true", help="Force HF_HUB_OFFLINE=1 using local checkpoints/hf cache")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload for development")
    args = parser.parse_args()

    alg_root = Path(__file__).resolve().parent
    os.chdir(alg_root)
    if str(alg_root) not in sys.path:
        sys.path.insert(0, str(alg_root))

    os.environ["E2E_DEVICE"] = args.device
    os.environ.setdefault("E2E_A090_LANG", "cs")
    os.environ.setdefault("E2E_WHISPER_A090", "medium")

    hf_cache = alg_root / "checkpoints" / "hf" / "hub"
    if args.offline or hf_cache.is_dir():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        if hf_cache.is_dir():
            os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_cache))

    missing = []
    for sub in ("checkpoints", "third_party"):
        if not (alg_root / sub).exists():
            missing.append(sub)
    if missing:
        print(f"[warn] Missing optional/runtime directories under {alg_root}: {', '.join(missing)}")
        print("[warn] Restore offline weights (checkpoints/) and clone upstream repos (third_party/) per README.md before running heavy models.")

    print(f"[info] Algorithm root : {alg_root}")
    print(f"[info] Device         : {os.environ['E2E_DEVICE']}")
    print(f"[info] Health check   : http://{args.host}:{args.port}/health")
    print(f"[info] Platform API   : http://{args.host}:{args.port}/api/process")

    import uvicorn

    uvicorn.run("app.backend.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
