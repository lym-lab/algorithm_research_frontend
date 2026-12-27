"""在 TTS venv 里批量生成"筛选用"克隆音（供主 venv 的 screen 工具读）。

    /opt/e2e-tts-venv/bin/python tools/gen_clones_for_screen.py \
        --manifest librispeech_spk4446_n100 --outdir results/screen_clones

输出：<outdir>/<tts>/<idx>.wav（idx = manifest 行号）
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

TTS_KEYS = ["speedy_speech", "fast_pitch", "glow_tts", "tacotron2_ddc", "tacotron2_dca", "your_tts"]


def transcript_for(wav_path: str) -> str:
    chap = os.path.dirname(wav_path)
    base = os.path.splitext(os.path.basename(wav_path))[0]
    for tf in glob.glob(os.path.join(chap, "*.trans.txt")):
        for line in open(tf, encoding="utf-8"):
            parts = line.strip().split(" ", 1)
            if len(parts) == 2 and parts[0] == base:
                return parts[1]
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="librispeech_spk4446_n100")
    ap.add_argument("--outdir", default="results/screen_clones")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tts", default=",".join(TTS_KEYS))
    args = ap.parse_args()

    import soundfile as sf

    from src.core.io import read_manifest
    from tools.tts_clone import clone

    rows = read_manifest(os.path.join(ROOT, "data", "manifests", f"{args.manifest}.jsonl"))
    if args.limit:
        rows = rows[: args.limit]
    keys = [k.strip() for k in args.tts.split(",") if k.strip()]
    n = 0
    for i, r in enumerate(rows):
        src = os.path.join(ROOT, r["path"])
        text = transcript_for(src)
        if not text:
            print(f"[skip] {i} 无转写")
            continue
        for k in keys:
            out = os.path.join(ROOT, args.outdir, k, f"{i:03d}.wav")
            if os.path.exists(out):
                continue
            try:
                wav, sr, _ = clone(k, text, ref_wav=src if k == "your_tts" else None)
            except Exception as e:  # noqa: BLE001
                print(f"[fail] {k} #{i}: {type(e).__name__}: {e}", flush=True)
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            sf.write(out, wav, sr)
            n += 1
        print(f"[{i + 1}/{len(rows)}] {os.path.basename(r['path'])}", flush=True)
    print(f"generated {n} clones -> {args.outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
