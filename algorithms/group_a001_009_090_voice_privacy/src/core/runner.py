"""run 目录与结果落盘。

一个 run 一个目录：
results/runs/<ts>_<sha>_<slug>_<exp>/
  metrics.json  config.json  env.json  cmd.txt  stdout.log
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from contextlib import contextmanager


def git_sha(root: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:  # noqa: BLE001
        return "nogit"


def env_fingerprint(root: str) -> dict:
    info = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    for mod in ("torch", "torchaudio", "numpy", "transformers", "librosa", "soundfile"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = None
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info["gpu_mem_gb"] = (
            round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
            if torch.cuda.is_available() else None
        )
    except Exception:  # noqa: BLE001
        pass
    try:
        from src.core.attacks import _ffmpeg

        out = subprocess.run([_ffmpeg(), "-version"], capture_output=True).stdout.decode(errors="ignore")
        info["ffmpeg"] = out.splitlines()[0] if out else None
    except Exception:  # noqa: BLE001
        info["ffmpeg"] = None
    lock = os.path.join(root, "requirements", "lock.txt")
    if os.path.exists(lock):
        import hashlib

        info["lock_sha256"] = hashlib.sha256(open(lock, "rb").read()).hexdigest()[:16]
    info["git_sha"] = git_sha(root)
    return info


class Run:
    def __init__(self, root: str, slug: str, exp: str, extra: str = ""):
        self.root = root
        self.slug = slug
        self.exp = exp
        ts = time.strftime("%Y-%m-%dT%H-%M-%S")
        sha = git_sha(root)
        name = f"{ts}_{sha}_{slug}_{exp}"
        if extra:
            name += f"_{extra}"
        self.dir = os.path.join(root, "results", "runs", name)
        os.makedirs(self.dir, exist_ok=True)
        self.metrics: dict = {
            "slug": slug,
            "exp": exp,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }

    def write(self) -> str:
        with open(os.path.join(self.dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=2, ensure_ascii=False)
        return self.dir

    def dump(self, name: str, obj) -> None:
        with open(os.path.join(self.dir, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)


@contextmanager
def tee_stdout(run: Run):
    """把 stdout 同时写入 run 目录的 stdout.log。"""
    path = os.path.join(run.dir, "stdout.log")
    f = open(path, "w", encoding="utf-8")

    class _T:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, s):
            for st in self.streams:
                st.write(s)
                st.flush()

        def flush(self):
            for st in self.streams:
                st.flush()

    old = sys.stdout
    sys.stdout = _T(old, f)
    try:
        yield
    finally:
        sys.stdout = old
        f.close()
