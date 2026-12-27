"""下载 E2E-VGuard 推理所需权重（HF 直链，带代理回退）。

不依赖 huggingface_hub，只用 urllib；每个文件下载后记录 size/sha256 到
weights/manifest.json，供 tools/check_weights.py 校验。

用法: python tools/download_weights.py [--only gsv,styletts2,campplus,wavlm]
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 国内直连用 hf-mirror.com；云主机上通过 HF_ENDPOINT 注入（见 docker/docker-compose.yml）
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def _proxies() -> list:
    """优先级：E2E_PROXY > HTTPS_PROXY > HTTP_PROXY > 直连 > 本机 Clash 7890。"""
    out = []
    for key in ("E2E_PROXY", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        v = os.environ.get(key)
        if v:
            out.append(v)
            break
    out += [None, "http://127.0.0.1:7890"]
    return out


PROXIES = _proxies()

# (repo, 远端路径, 本地相对路径)
FILES = [
    ("lj1995/GPT-SoVITS", "gsv-v2final-pretrained/s2G2333k.pth",
     "checkpoints/GSV/base_models/gsv-v2final-pretrained/s2G2333k.pth"),
    ("lj1995/GPT-SoVITS", "gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
     "checkpoints/GSV/base_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"),
    ("yl4579/StyleTTS2-LibriTTS", "Models/LibriTTS/epochs_2nd_00020.pth",
     "checkpoints/StyleTTS2/base_models/epochs_2nd_00020.pth"),
    ("yl4579/StyleTTS2-LibriTTS", "Models/LibriTTS/config.yml",
     "checkpoints/StyleTTS2/base_models/config.yml"),
    ("FunAudioLLM/CosyVoice-300M", "campplus.onnx",
     "checkpoints/CosyVoice/base_models/CosyVoice-300M/campplus.onnx"),
    ("microsoft/wavlm-base-plus", "pytorch_model.bin", "checkpoints/wavlm/pytorch_model.bin"),
    ("microsoft/wavlm-base-plus", "config.json", "checkpoints/wavlm/config.json"),
    ("facebook/wav2vec2-base-960h", "pytorch_model.bin",
     "checkpoints/wav2vec2-base-960h/pytorch_model.bin"),
    ("facebook/wav2vec2-base-960h", "config.json", "checkpoints/wav2vec2-base-960h/config.json"),
    ("facebook/wav2vec2-base-960h", "vocab.json", "checkpoints/wav2vec2-base-960h/vocab.json"),
    ("facebook/wav2vec2-base-960h", "preprocessor_config.json",
     "checkpoints/wav2vec2-base-960h/preprocessor_config.json"),
    ("facebook/wav2vec2-base-960h", "tokenizer_config.json",
     "checkpoints/wav2vec2-base-960h/tokenizer_config.json"),
    ("facebook/wav2vec2-base-960h", "special_tokens_map.json",
     "checkpoints/wav2vec2-base-960h/special_tokens_map.json"),
]

GROUPS = {
    "gsv": {"lj1995/GPT-SoVITS"},
    "styletts2": {"yl4579/StyleTTS2-LibriTTS"},
    "campplus": {"FunAudioLLM/CosyVoice-300M"},
    "wavlm": {"microsoft/wavlm-base-plus"},
    "wav2vec2": {"facebook/wav2vec2-base-960h"},
}


def _open(url: str, timeout: int = 60):
    last = None
    for proxy in PROXIES:
        try:
            if proxy:
                op = urllib.request.build_opener(
                    urllib.request.ProxyHandler({"http": proxy, "https": proxy})
                )
            else:
                op = urllib.request.build_opener()
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            return op.open(req, timeout=timeout)
        except Exception as e:  # noqa: BLE001
            last = e
    raise last


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(repo: str, remote: str, local_rel: str) -> dict:
    dest = os.path.join(ROOT, local_rel)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = f"{HF_ENDPOINT}/{repo}/resolve/main/{remote}?download=true"
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        print(f"[skip] {local_rel} ({os.path.getsize(dest)/1e6:.1f} MB)")
    else:
        print(f"[get ] {repo}/{remote}")
        r = _open(url)
        total = int(r.headers.get("content-length") or 0)
        done = 0
        tmp = dest + ".part"
        with open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r      {done/1e6:8.1f}/{total/1e6:8.1f} MB", end="")
        print()
        os.replace(tmp, dest)
    return {
        "repo": repo,
        "remote": remote,
        "path": local_rel.replace("\\", "/"),
        "size": os.path.getsize(dest),
        "sha256": sha256_of(dest),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="逗号分隔的组名: " + ",".join(GROUPS))
    args = ap.parse_args()
    only = {x.strip() for x in args.only.split(",") if x.strip()}

    manifest_path = os.path.join(ROOT, "weights", "manifest.json")
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)

    entries = []
    for repo, remote, local_rel in FILES:
        if only and not any(repo in GROUPS.get(g, set()) for g in only):
            continue
        entries.append(download(repo, remote, local_rel))

    for e in entries:
        manifest[e["path"]] = {k: e[k] for k in ("repo", "remote", "size", "sha256")}
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(manifest.items())), f, indent=2, ensure_ascii=False)
    print(f"manifest -> {manifest_path} ({len(manifest)} files)")


if __name__ == "__main__":
    sys.exit(main())
