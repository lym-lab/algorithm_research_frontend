"""补下载：ModelScope 的 ASV 权重 + HF 的 XTTS-v2（download_data.py 只管单文件且依赖 HEAD 大小）。

ModelScope 的 resolve 接口不返回 content-length（HEAD 是 200 + 空），所以大小写死在这里，
下载完按字节数校验；支持 Range 断点续传。

用法：
    python tools/fetch_extra.py --only campplus,eres2net
    python tools/fetch_extra.py --only xtts
    python tools/fetch_extra.py --list
"""
from __future__ import annotations

import argparse
import os
import sys

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "checkpoints")

MS = "https://www.modelscope.cn/models/{repo}/resolve/master/{file}"
HF = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")

# key: (说明, url, 本地路径, 字节数)
ITEMS = {
    "campplus": (
        "Cam++ 中文 SV（a009 Table 2 第 4 个 ASV）",
        MS.format(repo="iic/speech_campplus_sv_zh-cn_16k-common", file="campplus_cn_common.bin"),
        os.path.join(CKPT, "asv", "campplus", "campplus_cn_common.bin"),
        28_036_335,
    ),
    "eres2net": (
        "ERes2Net 中文 SV（第 5 个 ASV）",
        MS.format(repo="iic/speech_eres2net_sv_zh-cn_16k-common", file="pretrained_eres2net_aug.ckpt"),
        os.path.join(CKPT, "asv", "eres2net", "pretrained_eres2net_aug.ckpt"),
        221_210_095,
    ),
    "xtts_model": (
        "XTTS-v2 权重（a001 Table 2 零样本单列）",
        f"{HF}/coqui/XTTS-v2/resolve/main/model.pth",
        os.path.join(CKPT, "xtts", "model.pth"),
        1_867_929_118,
    ),
    "xtts_config": (
        "XTTS-v2 config",
        f"{HF}/coqui/XTTS-v2/resolve/main/config.json",
        os.path.join(CKPT, "xtts", "config.json"),
        0,
    ),
    "xtts_vocab": (
        "XTTS-v2 vocab",
        f"{HF}/coqui/XTTS-v2/resolve/main/vocab.json",
        os.path.join(CKPT, "xtts", "vocab.json"),
        0,
    ),
    "xtts_speakers": (
        "XTTS-v2 speakers",
        f"{HF}/coqui/XTTS-v2/resolve/main/speakers_xtts.pth",
        os.path.join(CKPT, "xtts", "speakers_xtts.pth"),
        0,
    ),
}


def fetch(key: str) -> bool:
    desc, url, dest, size = ITEMS[key]
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if size and have == size:
        print(f"[skip] {key} 已完整 {have / 1e6:.1f} MB")
        return True
    headers = {"User-Agent": "Mozilla/5.0"}
    if have:
        headers["Range"] = f"bytes={have}-"
    mode = "ab" if have else "wb"
    with requests.get(url, headers=headers, stream=True, timeout=120, allow_redirects=True) as r:
        if r.status_code not in (200, 206):
            print(f"[{key}] HTTP {r.status_code}")
            return False
        total = size or int(r.headers.get("content-length") or 0)
        with open(dest, mode) as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    got = os.path.getsize(dest)
    ok = (not total) or got == total
    print(f"[{'ok' if ok else 'bad'}] {key} {got / 1e6:.1f} MB" + ("" if ok else f" / 期望 {total / 1e6:.1f} MB"))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="逗号分隔；留空=全部")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for k, (desc, url, dest, size) in ITEMS.items():
            print(f"{k:16s} {size / 1e6:8.1f} MB  {desc}\n{'':16s} {url}")
        return 0
    keys = [k.strip() for k in args.only.split(",") if k.strip()] or list(ITEMS)
    bad = [k for k in keys if not fetch(k)]
    print("==> 失败：" + (", ".join(bad) if bad else "无"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
