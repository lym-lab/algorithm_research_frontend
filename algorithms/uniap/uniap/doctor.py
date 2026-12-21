"""Report readiness without installing dependencies or downloading weights."""

import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import hashlib
from pathlib import Path


def main():
    packages = {}
    for name in ("numpy", "torch", "tensorflow", "tensorflow-cpu", "deepspeech", "soundfile"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu = None
    if shutil.which("nvidia-smi"):
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
            gpu = result.stdout.strip() if result.returncode == 0 else result.stderr.strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            gpu = str(exc)
    blocking = []
    model = Path("models/deepspeech093.npz")
    digest = None
    if model.exists():
        hasher = hashlib.sha256()
        with model.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(block)
        digest = hasher.hexdigest()
    else:
        blocking.append("converted genuine DeepSpeech weights missing")
    for filename in ("models/port-parity.json", "models/preflight.json"):
        path = Path(filename)
        try:
            report = json.loads(path.read_text())
            if not report.get("passed") or report.get("model_sha256") != digest:
                blocking.append(filename + " failed or belongs to different weights")
        except (OSError, ValueError):
            blocking.append(filename + " unavailable")
    for filename in ("data/prepared/train.jsonl", "data/prepared/test.jsonl"):
        if not Path(filename).exists():
            blocking.append(filename + " unavailable")
    if packages["torch"]:
        import torch
        if not torch.cuda.is_available():
            blocking.append("PyTorch CUDA unavailable")
    else:
        blocking.append("PyTorch not installed")
    print(json.dumps({"python": sys.version, "platform": platform.platform(),
                      "packages": packages, "nvidia_gpu": gpu,
                      "training_ready": not blocking,
                      "blocking": blocking,
                      "note": "readiness is not paper result reproduction"}, indent=2))


if __name__ == "__main__":
    main()
