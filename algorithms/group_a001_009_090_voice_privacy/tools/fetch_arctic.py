"""下载 CMU ARCTIC（6 个说话人，a001 Figure 4a 的多说话人实验）。

官网 `packed/` 目录下每个说话人一个 tar.bz2（约 70–80 MB），没有整包 tarball。
`http://festvox.org/cmu_arctic/packed/cmu_us_<spk>_arctic.tar.bz2`

用法：
    python tools/fetch_arctic.py            # 下全部 6 个
    python tools/fetch_arctic.py --only bdl,slt
"""
from __future__ import annotations

import argparse
import os
import sys
import tarfile

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "data", "src", "arctic")
SPEAKERS = ["bdl", "slt", "clb", "rms", "awb", "jmk"]  # 4 男 2 女，论文用的是这一套
BASE = "http://festvox.org/cmu_arctic/packed/cmu_us_{spk}_arctic.tar.bz2"


def fetch(spk: str) -> bool:
    url = BASE.format(spk=spk)
    tar_path = os.path.join(DEST, f"cmu_us_{spk}_arctic.tar.bz2")
    os.makedirs(DEST, exist_ok=True)
    if os.path.exists(tar_path) and os.path.getsize(tar_path) > 60 * 1024 * 1024:
        print(f"[skip] {spk} 已下载 {os.path.getsize(tar_path) / 1e6:.0f} MB")
    else:
        with requests.get(url, stream=True, timeout=180, headers={"User-Agent": "Mozilla/5.0"}) as r:
            r.raise_for_status()
            with open(tar_path, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        print(f"[ok] {spk} -> {os.path.getsize(tar_path) / 1e6:.0f} MB")
    # 解包到 data/src/arctic/<spk>/
    out_dir = os.path.join(DEST, spk)
    os.makedirs(out_dir, exist_ok=True)
    with tarfile.open(tar_path, "r:bz2") as t:
        t.extractall(out_dir)
    wavs = sum(1 for _ in os.scandir(os.path.join(out_dir, f"cmu_us_{spk}_arctic", "wav"))) \
        if os.path.isdir(os.path.join(out_dir, f"cmu_us_{spk}_arctic", "wav")) else 0
    print(f"[extract] {spk}: {wavs} wav")
    return wavs > 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    spks = [s.strip() for s in args.only.split(",") if s.strip()] or SPEAKERS
    bad = [s for s in spks if not fetch(s)]
    print("==> 失败：" + (", ".join(bad) if bad else "无"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
