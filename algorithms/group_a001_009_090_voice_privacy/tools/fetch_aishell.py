"""下载 AISHELL-1（a009 Table 7 的中文列）到 data/src/data_aishell.tgz。

用法：python tools/fetch_aishell.py [--url ...] [--dest ...]
单连接 + 断点续传即可（Windows 直连 openslr 约 11 MB/s）。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = "https://www.openslr.org/resources/33/data_aishell.tgz"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT)
    ap.add_argument("--dest", default=os.path.join(ROOT, "data", "src", "data_aishell.tgz"))
    ap.add_argument("--mirror", default="https://openslr.magicdatatech.com/resources/33/data_aishell.tgz")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.dest), exist_ok=True)
    for url in (args.url, args.mirror):
        have = os.path.getsize(args.dest) if os.path.exists(args.dest) else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 60)) as r:
                if r.status_code not in (200, 206):
                    print(f"[skip] {url} -> HTTP {r.status_code}")
                    continue
                total = have + int(r.headers.get("content-length") or 0)
                with open(args.dest, "ab" if have else "wb") as f:
                    done, last = have, time.time()
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 20:
                            print(f"{done / 1e9:.2f}/{total / 1e9:.2f} GB  {done / 1e6 / (time.time() - last):.1f} MB/s", flush=True)
                            last = time.time()
            if os.path.getsize(args.dest) >= total * 0.999:
                print("DONE", os.path.getsize(args.dest))
                return 0
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {url}: {type(e).__name__}: {e}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
