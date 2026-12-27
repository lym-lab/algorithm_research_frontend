"""从目录构建评测 manifest（固定排序、带 sha256），禁止用 glob 当场当评测集。"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.io import load_audio, manifest_sha256, sha256_file, write_manifest  # noqa: E402

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


def speaker_of(name: str) -> str:
    # librispeech_p1089-134686-0001.wav -> 1089
    base = os.path.splitext(os.path.basename(name))[0]
    for part in base.split("_"):
        if part.startswith("p") and "-" in part:
            return part.split("-")[0][1:]
    return base


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="音频目录")
    ap.add_argument("--out", required=True, help="输出 jsonl 路径（相对 data/manifests 亦可）")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    files = []
    for dirpath, _dirnames, filenames in os.walk(args.src):
        for f in filenames:
            if os.path.splitext(f)[1].lower() in AUDIO_EXT:
                files.append(os.path.join(dirpath, f))
    files.sort()
    if args.limit:
        files = files[: args.limit]
    if not files:
        print(f"no audio under {args.src}")
        return 1

    rows = []
    for p in files:
        a = load_audio(p, sr=None)
        rows.append({
            "path": os.path.relpath(p, ROOT).replace("\\", "/"),
            "sha256": sha256_file(p),
            "dur": round(a.duration, 3),
            "sr": a.sr,
            "split": args.split,
            "spk": speaker_of(p),
        })

    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    write_manifest(out, rows)
    print(f"{len(rows)} rows -> {out}")
    print(f"manifest_sha256 = {manifest_sha256(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
