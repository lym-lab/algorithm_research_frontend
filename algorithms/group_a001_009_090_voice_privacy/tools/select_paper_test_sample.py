"""从**压缩包**直接做论文口径的 80/20 划分，并只解出抽中的测试样本。

场景：服务器到 OpenSLR 只有 0.5 MB/s，但本机 11 MB/s、上传 8.7 MB/s。
所以在本机：读 tar 的文件列表 → 按论文协议随机 80/20 → 从 20% 测试集里抽 N 条 →
只解出这 N 条 wav（几十 MB）→ 上传。这样既严格（划分基于**全量**池子），又不用搬 7.7 GB。

用法：
    python tools/select_paper_test_sample.py \
        --tar data/src/libritts_train_clean_100.tar.gz \
        --name libritts_train100_80_20 --n 100 \
        --root-in-tar LibriTTS/train-clean-100
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.io import load_audio, manifest_sha256, sha256_file, write_manifest  # noqa: E402
from src.core.seeds import stable_seed  # noqa: E402

AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20251209)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--root-in-tar", default="", help="只统计该前缀下的音频（如 LibriTTS/train-clean-100）")
    ap.add_argument("--dest", default="data/src", help="解包目标目录（相对仓库根）")
    args = ap.parse_args()

    tar_path = args.tar if os.path.isabs(args.tar) else os.path.join(ROOT, args.tar)
    with tarfile.open(tar_path, "r:gz") as tf:
        names = [m.name.lstrip("./") for m in tf.getmembers()
                 if m.isfile() and os.path.splitext(m.name)[1].lower() in AUDIO_EXT]
    if args.root_in_tar:
        names = [n for n in names if n.startswith(args.root_in_tar)]
    names.sort()
    total = len(names)
    if not total:
        print("压缩包里没有音频")
        return 1

    idx = list(range(total))
    random.Random(stable_seed("paper_split", args.name, str(args.seed))).shuffle(idx)
    n_train = int(round(total * args.train_ratio))
    test_idx = idx[n_train:]
    picked = sorted(test_idx[: args.n])

    dest = os.path.join(ROOT, args.dest)
    os.makedirs(dest, exist_ok=True)
    rows = []
    with tarfile.open(tar_path, "r:gz") as tf:
        members = {m.name.lstrip("./"): m for m in tf.getmembers() if m.isfile()}
        for i in picked:
            name = names[i]
            tf.extract(members[name], path=dest)
            p = os.path.join(dest, name)
            a = load_audio(p, sr=None)
            rows.append({
                "path": os.path.relpath(p, ROOT).replace("\\", "/"),
                "sha256": sha256_file(p),
                "dur": round(a.duration, 3),
                "sr": a.sr,
                "split": "test",
                "spk": os.path.basename(os.path.dirname(os.path.dirname(name))),
            })

    out = os.path.join(ROOT, "data", "manifests", f"{args.name}_test.jsonl")
    write_manifest(out, rows)
    meta = {
        "protocol": "paper 80/20 random split (a001 §4.1); test sample drawn from the 20% test split",
        "tar": os.path.relpath(tar_path, ROOT).replace("\\", "/"),
        "pool_n": total, "seed": args.seed,
        "train_n": n_train, "test_n": total - n_train,
        "test_sample_n": len(rows),
        "test_manifest": os.path.relpath(out, ROOT).replace("\\", "/"),
        "test_manifest_sha256": manifest_sha256(out),
    }
    json.dump(meta, open(os.path.join(ROOT, "data", "manifests", f"{args.name}_split_meta.json"),
                         "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"pool={total}  train={n_train}  test={total - n_train}  picked={len(rows)}")
    print(f"-> {os.path.relpath(out, ROOT)}  sha256={manifest_sha256(out)[:12]}")
    print(f"extracted to {os.path.relpath(dest, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
