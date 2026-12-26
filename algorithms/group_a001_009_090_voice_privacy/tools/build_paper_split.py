"""按论文口径做 80/20 划分（a001 §4.1："each dataset randomly allocated 80% for training,
20% for testing; 若模型需要验证集，取训练集的 10%"）。

两种用法：
1) 全量划分（会把每一行都算 sha256/duration，33k 条要半小时）：
       python tools/build_paper_split.py --src data/src/LibriTTS/train-clean-100 --name libritts_train100
2) **只物化测试抽样**（严格协议 + 计算预算受限时用，本项目的选择）：
       python tools/build_paper_split.py --src data/src/LibriTTS/train-clean-100 \
           --name libritts_train100_80_20 --test-sample 100
   划分仍然是对**全量**做带种子的 80/20 随机划分，只对从 20% 测试集里抽出的
   N 条计算 sha256/duration 并落 manifest；但会写一份 `_split_meta.json` 记录
   池子大小、种子、train/val/test 各多少条、抽样多少条，保证可审计。

规则：固定排序 → `stable_seed` 播种 → shuffle（跨机器可复现）。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.io import load_audio, manifest_sha256, sha256_file, write_manifest  # noqa: E402
from src.core.seeds import stable_seed  # noqa: E402

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


def collect(src: str) -> list[str]:
    files = []
    for dp, _dn, fn in os.walk(src):
        for f in fn:
            if os.path.splitext(f)[1].lower() in AUDIO_EXT:
                files.append(os.path.join(dp, f))
    files.sort()
    return files


def speaker_of(path: str) -> str:
    base = os.path.splitext(os.path.basename(path))[0]
    for part in base.replace("-", "_").split("_"):
        digits = part[1:] if part.startswith("p") else part
        if digits.isdigit():
            return digits
    parent = os.path.basename(os.path.dirname(path))
    return parent or base


def row(path: str, split: str, with_audio: bool) -> dict:
    r = {"path": os.path.relpath(path, ROOT).replace("\\", "/"), "spk": speaker_of(path), "split": split}
    if with_audio:
        a = load_audio(path, sr=None)
        r.update({"sha256": sha256_file(path), "dur": round(a.duration, 3), "sr": a.sr})
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--name", required=True, help="manifest 前缀")
    ap.add_argument("--seed", type=int, default=20251209)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--val-ratio", type=float, default=0.1, help="从训练集里再切出的验证集比例")
    ap.add_argument("--test-sample", type=int, default=0,
                    help=">0 时只物化测试集里的 N 条（划分仍对全量做）")
    ap.add_argument("--write-trainval", action="store_true",
                    help="同时写 train/val manifest（只有 path/spk，不含 sha256/dur）")
    args = ap.parse_args()

    src = args.src if os.path.isabs(args.src) else os.path.join(ROOT, args.src)
    files = collect(src)
    if not files:
        print(f"no audio under {src}")
        return 1

    idx = list(range(len(files)))
    random.Random(stable_seed("paper_split", args.name, str(args.seed))).shuffle(idx)
    n = len(idx)
    n_train = int(round(n * args.train_ratio))
    train_i, rest_i = idx[:n_train], idx[n_train:]
    n_val = int(round(n_train * args.val_ratio))
    val_i, train_i = train_i[:n_val], train_i[n_val:]

    outdir = os.path.join(ROOT, "data", "manifests")
    os.makedirs(outdir, exist_ok=True)

    if args.test_sample:
        test_i = rest_i[: args.test_sample]
        rows = [row(files[i], "test", with_audio=True) for i in test_i]
        out = os.path.join(outdir, f"{args.name}_test.jsonl")
        write_manifest(out, rows)
        meta = {
            "protocol": "paper 80/20 random split (a001 §4.1)",
            "pool": os.path.relpath(src, ROOT).replace("\\", "/"),
            "pool_n": n, "seed": args.seed,
            "train_n": len(train_i), "val_n": len(val_i), "test_n": len(rest_i),
            "test_sample_n": len(test_i),
            "test_manifest": os.path.relpath(out, ROOT).replace("\\", "/"),
            "test_manifest_sha256": manifest_sha256(out),
            "note": "划分对全量池子做；只对抽样出的 N 条计算 sha256/duration",
        }
        json.dump(meta, open(os.path.join(outdir, f"{args.name}_split_meta.json"), "w",
                             encoding="utf-8"), indent=2, ensure_ascii=False)
        print(f"pool={n}  train={len(train_i)}  val={len(val_i)}  test={len(rest_i)}")
        print(f"test sample={len(test_i)} -> {os.path.relpath(out, ROOT)}  sha256={manifest_sha256(out)[:12]}")
        return 0

    for split, ids in (("train", train_i), ("val", val_i)):
        rows = [row(files[i], split, with_audio=args.write_trainval) for i in ids]
        if args.write_trainval:
            write_manifest(os.path.join(outdir, f"{args.name}_{split}.jsonl"), rows)
            print(f"{split:5s} {len(rows):6d} -> {args.name}_{split}.jsonl")
    rows = [row(files[i], "test", with_audio=True) for i in rest_i]
    out = os.path.join(outdir, f"{args.name}_test.jsonl")
    write_manifest(out, rows)
    print(f"test  {len(rows):6d} -> {os.path.relpath(out, ROOT)}  sha256={manifest_sha256(out)[:12]}")
    print(f"pool={n}  train={len(train_i)}  val={len(val_i)}  test={len(rest_i)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
