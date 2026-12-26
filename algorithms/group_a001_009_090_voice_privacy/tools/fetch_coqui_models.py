"""下载 Coqui TTS 的 6 个 LJSpeech/多语模型（a009 Table 2 的攻击链）。

为什么要这个脚本：coqui-tts 0.28 的下载器在国内很慢（服务器实测 10 分钟 6.8 MB），
而 coqui.gateway.scarf.sh 的 zip 直链在 Windows 上约 0.8 MB/s，可断点续传。
下载后按 TTS 的缓存布局解包（`<TTS_HOME>/tts/<name>/`、`<TTS_HOME>/vocoder/<name>/`），
再整体上传到服务器，设 `TTS_HOME` 即可离线加载。

用法：
    python tools/fetch_coqui_models.py --list
    python tools/fetch_coqui_models.py --only glow_tts
    python tools/fetch_coqui_models.py            # 全部
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zipfile

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.environ.get("E2E_TTS_MODELS", os.path.join(ROOT, "coqui_models"))
INDEX = "https://raw.githubusercontent.com/coqui-ai/TTS/dev/TTS/.models.json"

# key -> (lang, dataset, model)
MODELS = {
    "speedy_speech": ("en", "ljspeech", "speedy-speech"),
    "fast_pitch": ("en", "ljspeech", "fast_pitch"),
    "your_tts": ("multilingual", "multi-dataset", "your_tts"),
    "glow_tts": ("en", "ljspeech", "glow-tts"),
    "tacotron2_ddc": ("en", "ljspeech", "tacotron2-DDC"),
    "tacotron2_dca": ("en", "ljspeech", "tacotron2-DCA"),
}


def index() -> dict:
    return requests.get(INDEX, timeout=60).json()


def resolve(d: dict, key: str):
    lang, dataset, model = MODELS[key]
    entry = d["tts_models"][lang][dataset][model]
    url = entry["github_rls_url"]
    voc = entry.get("default_vocoder") or ""
    voc_url = None
    if voc:
        vl, vd, vm = voc.split("/")[-3:]
        voc_url = d["vocoder_models"][vl][vd][vm]["github_rls_url"]
    return url, voc, voc_url


def name_of(url: str) -> str:
    # https://.../tts_models--en--ljspeech--fast_pitch.zip
    return os.path.basename(url).replace(".zip", "")


def download(url: str, dest_zip: str, attempts: int = 6) -> None:
    """带断点续传与重试的下载：coqui 的 CDN 在大文件上会中途挂住，必须按 Range 续传。"""
    os.makedirs(os.path.dirname(dest_zip), exist_ok=True)
    # 先 HEAD 拿总大小：已经完整就直接返回（否则续传会 416）
    try:
        h = requests.head(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30, allow_redirects=True)
        total_head = int(h.headers.get("content-length") or 0)
        if total_head and os.path.exists(dest_zip) and os.path.getsize(dest_zip) == total_head:
            print(f"    skip（已完整 {total_head / 1e6:.1f} MB）", flush=True)
            return
    except Exception:  # noqa: BLE001
        total_head = 0
    for attempt in range(1, attempts + 1):
        have = os.path.getsize(dest_zip) if os.path.exists(dest_zip) else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 60),
                              allow_redirects=True) as r:
                if r.status_code == 416:
                    print("    416（已到文件末尾），视为完成", flush=True)
                    return
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                total = have + int(r.headers.get("content-length") or 0)
                # 服务端若忽略 Range 返回 200（整文件），必须从头写，否则会拼出坏 zip
                if r.status_code == 200 and have:
                    have = 0
                    total = int(r.headers.get("content-length") or 0)
                mode = "ab" if have else "wb"
                with open(dest_zip, mode) as f:
                    done = have
                    last = time.time()
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 15:
                            print(f"    {done / 1e6:.1f}/{total / 1e6:.1f} MB", flush=True)
                            last = time.time()
                if not total or os.path.getsize(dest_zip) >= total:
                    print(f"    done {os.path.getsize(dest_zip) / 1e6:.1f} MB", flush=True)
                    return
        except Exception as e:  # noqa: BLE001
            print(f"    retry {attempt}/{attempts}: {type(e).__name__}: {e}", flush=True)
        time.sleep(3)
    raise RuntimeError(f"下载失败：{url}")


def unpack(zip_path: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)


def fetch(d: dict, key: str) -> bool:
    url, voc, voc_url = resolve(d, key)
    tts_name = name_of(url)
    print(f"[{key}] {tts_name}  {url}")
    zip_path = os.path.join(DEST, "zips", f"{tts_name}.zip")
    download(url, zip_path)
    unpack(zip_path, os.path.join(DEST, "tts", tts_name))
    print(f"  -> {os.path.join(DEST, 'tts', tts_name)}")
    if voc_url:
        vname = name_of(voc_url)
        print(f"  vocoder: {vname}")
        vzip = os.path.join(DEST, "zips", f"{vname}.zip")
        download(voc_url, vzip)
        unpack(vzip, os.path.join(DEST, "vocoder", vname))
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    d = index()
    keys = [k.strip() for k in args.only.split(",") if k.strip()] or list(MODELS)
    if args.list:
        for k in keys:
            url, voc, _ = resolve(d, k)
            print(f"{k:14s} {name_of(url):48s} vocoder={voc or '-'}")
        return 0
    for k in keys:
        try:
            fetch(d, k)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {k}: {type(e).__name__}: {e}")
    print("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
