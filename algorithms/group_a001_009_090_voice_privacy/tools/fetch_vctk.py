"""下载 VCTK 0.92（VPC 的 Table 2 需要）。

    https://datashare.ed.ac.uk/download/DS_10283_3443.zip  (~11.7 GB)

用法：
    python tools/fetch_vctk.py [--dest data/src/vctk.zip]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = "https://datashare.ed.ac.uk/download/DS_10283_3443.zip"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=os.path.join(ROOT, "data", "src", "vctk.zip"))
    ap.add_argument("--url", default=URL)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.dest), exist_ok=True)

    for attempt in range(1, 6):
        have = os.path.getsize(args.dest) if os.path.exists(args.dest) else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with requests.get(args.url, headers=headers, stream=True, timeout=(30, 60),
                              allow_redirects=True) as r:
                if r.status_code == 416:
                    print("416 -> done")
                    return 0
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                total = have + int(r.headers.get("content-length") or 0)
                if r.status_code == 200 and have:
                    have, total = 0, int(r.headers.get("content-length") or 0)
                with open(args.dest, "ab" if have else "wb") as f:
                    done, last = have, time.time()
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 20:
                            print(f"{done/1e9:.2f}/{total/1e9:.2f} GB", flush=True)
                            last = time.time()
            print("done", os.path.getsize(args.dest))
            return 0
        except Exception as e:  # noqa: BLE001
            print(f"retry {attempt}: {type(e).__name__}: {e}", flush=True)
            time.sleep(5)
    return 1


if __name__ == "__main__":
    sys.exit(main())
