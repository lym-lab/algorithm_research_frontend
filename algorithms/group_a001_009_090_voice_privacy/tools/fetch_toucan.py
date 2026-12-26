"""拉取 IMS-Toucan 子模块代码（codeload zip，不依赖 git 子模块/命名管道）。

背景：`tasks.py upstream` 用了 `--no-recurse-submodules`，导致
`third_party/speaker-anonymization/anonymization/modules/tts/IMSToucan` 是空目录；
而沙箱里 `git submodule update` 会因 Windows 命名管道受限而失败，所以用 HTTPS zip。

用法：
    python tools/fetch_toucan.py            # 按 .gitmodules 里的 commit 拉取
    python tools/fetch_toucan.py --check    # 只检查是否已就位
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB = os.path.join(ROOT, "third_party", "speaker-anonymization", "anonymization", "modules", "tts", "IMSToucan")
# 与 third_party/speaker-anonymization/.gitmodules 的 gitlink 一致
PIN = "dab8fe99199e707f869a219e836b69e53f13c528"
URL = f"https://codeload.github.com/DigitalPhonetics/IMS-Toucan/zip/{PIN}"


def ready() -> bool:
    return os.path.exists(os.path.join(SUB, "Preprocessing", "TextFrontend.py"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if ready():
        print(f"IMS-Toucan already present: {SUB}")
        return 0
    if args.check:
        print(f"missing: {SUB}")
        return 1

    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req, timeout=180).read()
    z = zipfile.ZipFile(io.BytesIO(data))
    top = z.namelist()[0].split("/")[0]
    n = 0
    for m in z.namelist():
        if not m.startswith(top + "/") or m.endswith("/"):
            continue
        dst = os.path.join(SUB, m[len(top) + 1:])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(z.read(m))
        n += 1
    print(f"extracted {n} files -> {SUB}")
    return 0 if ready() else 1


if __name__ == "__main__":
    sys.exit(main())
