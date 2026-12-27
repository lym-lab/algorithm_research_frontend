"""下载 a090（Interspeech 2025 代码切换匿名化）所需的模型与代码。

    embedding_gan.pt    人工说话人嵌入生成器
    ToucanTTS_Meta.pt   TTS
    Vocoder.pt          HiFiGAN 声码器
    asv_orig.zip        VPC2024 的 ASV 攻击模型（评测用）
    IMS-Toucan 源码     repo 的 submodule（speaker-anonymization 的 modules/tts/IMSToucan）

用法：
    python tools/fetch_a090_models.py [--only gan,tts,vocoder,asv,toucan]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.environ.get("E2E_A090_DIR", os.path.join(ROOT, "a090_assets"))

FILES = {
    "gan": ("https://github.com/DigitalPhonetics/IMS-Toucan/releases/download/v3.0/embedding_gan.pt",
            "embedding_gan.pt"),
    "tts": ("https://github.com/DigitalPhonetics/IMS-Toucan/releases/download/v3.1/ToucanTTS_Meta.pt",
            "ToucanTTS_Meta.pt"),
    "vocoder": ("https://github.com/DigitalPhonetics/IMS-Toucan/releases/download/v3.1.1/Vocoder.pt",
                "Vocoder.pt"),
    "asv": ("https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/releases/download/pre_model.zip/asv_orig.zip",
            "asv_orig.zip"),
    "toucan": ("https://github.com/DigitalPhonetics/IMS-Toucan/archive/refs/heads/main.zip",
               "IMS-Toucan-main.zip"),
}


def fetch(url: str, dest: str, attempts: int = 5) -> bool:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for i in range(1, attempts + 1):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 60), allow_redirects=True) as r:
                if r.status_code == 416:
                    print("  416 -> 视为完成")
                    return True
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                total = have + int(r.headers.get("content-length") or 0)
                if r.status_code == 200 and have:
                    have = 0
                    total = int(r.headers.get("content-length") or 0)
                with open(dest, "ab" if have else "wb") as f:
                    done, last = have, time.time()
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 15:
                            print(f"  {done / 1e6:.1f}/{total / 1e6:.1f} MB", flush=True)
                            last = time.time()
            print(f"  done {os.path.getsize(dest) / 1e6:.1f} MB")
            return True
        except Exception as e:  # noqa: BLE001
            print(f"  retry {i}/{attempts}: {type(e).__name__}: {e}", flush=True)
            time.sleep(3)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    keys = [k.strip() for k in args.only.split(",") if k.strip()] or list(FILES)
    for k in keys:
        url, name = FILES[k]
        print(f"[{k}] {name}  <- {url}")
        ok = fetch(url, os.path.join(DEST, name))
        print("  OK" if ok else "  FAIL")
    print("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
