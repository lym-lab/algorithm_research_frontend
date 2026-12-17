"""Shared, offline model selection for the platform and Gradio."""
import hashlib
import os
from pathlib import Path
from functools import lru_cache
import threading

HOME = Path(os.environ.get("HF_HOME") or Path(__file__).resolve().parents[1]/"data"/"hf-cache").resolve()
HUB = Path(os.environ.get("HF_HUB_CACHE") or HOME/"hub").resolve()
SPEECH = "facebook/wav2vec2-large-960h-lv60-self"
ENTITIES = "dbmdz/bert-large-cased-finetuned-conll03-english"
SPECS = {
    SPEECH: ("54074b1c16f4de6a5ad59affb4caa8f2ea03a119", "pytorch_model.bin",
             "00b604cf4d28e86559e8adaeb3a186daa89dc37f5ab216771a0a15a26db0de9f", 1262055246),
    ENTITIES: ("4c534963167c08d4b8ff1f88733cf2930f86add0", "model.safetensors",
               "9a90b161380a5549418764749cabe9257dce2df7fa58bcec648289f00f982ebb", 1334400964)
}
INFERENCE = threading.Lock()


def snapshot(name):
    return HUB / ("models--" + name.replace("/", "--")) / "snapshots" / SPECS[name][0]


def required(name):
    common = ["config.json", "vocab.txt", "tokenizer_config.json"] if name == ENTITIES else [
        "config.json", "vocab.json", "preprocessor_config.json", "tokenizer_config.json", "special_tokens_map.json"]
    return common + [SPECS[name][1]]


def present(name):
    root = snapshot(name)
    return all((root/f).is_file() and (root/f).stat().st_size for f in required(name)) and (
        (root/SPECS[name][1]).stat().st_size == SPECS[name][3])


@lru_cache(maxsize=8)
def digest(path, mtime, size):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def checked(name):
    root = snapshot(name)
    _, filename, expected, _ = SPECS[name]
    if not present(name):
        raise FileNotFoundError(f"Missing or incomplete model: {root}")
    path = root / filename
    stat = path.stat()
    if digest(path, stat.st_mtime_ns, stat.st_size) != expected:
        raise ValueError(f"SHA-256 mismatch: {filename}")
    return str(root)


@lru_cache(maxsize=1)
def device():
    from src.device import pick_device
    if os.getenv("SG_DEVICE"):
        return pick_device(os.environ["SG_DEVICE"])
    selected = pick_device()
    if selected.startswith("cuda"):
        import torch
        if torch.cuda.mem_get_info()[0] < 3500 * 1024**2:
            return "cpu"
    return selected


def local_ui():
    # The local demo has no network dependency. Do not change system proxy settings.
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    for key in ("ALL_PROXY", "HTTP_PROXY", "HTTPS_PROXY"):
        for spelling in (key, key.lower()):
            if os.environ.get(spelling, "").lower().startswith("socks"):
                os.environ.pop(spelling, None)
    os.environ["NO_PROXY"] = ",".join(filter(None,[os.getenv("NO_PROXY"),"127.0.0.1","localhost"]))
