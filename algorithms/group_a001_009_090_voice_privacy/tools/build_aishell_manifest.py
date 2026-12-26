"""从 AISHELL-1 里按 a009 的单说话人协议抽 100 条（70 训 / 30 测），生成 manifest。

论文 Table 7 用 AISHELL（中文）做跨数据集验证；与主实验一致，仍是"单说话人 100 条、70/30"。

用法：
    python tools/build_aishell_manifest.py --src data/src/data_aishell --name aishell_n100 --n 100
"""
from __future__ import annotations

import argparse
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.io import load_audio, manifest_sha256, sha256_file, write_manifest  # noqa: E402
from src.core.seeds import stable_seed  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/src/data_aishell")
    ap.add_argument("--name", default="aishell_n100")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--split", default="train", help="wav/<split>/S****/ 下的子集")
    ap.add_argument("--train-ratio", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=20251209)
    args = ap.parse_args()

    src = os.path.join(ROOT, args.src)
    if not os.path.isdir(src):
        print(f"缺数据：{src}")
        return 1

    # 先按说话人聚合，挑条数最多的一个
    by_spk: dict[str, list[str]] = {}
    for dp, _dn, fns in os.walk(os.path.join(src, "wav", args.split)):
        spk = os.path.basename(dp)
        for f in fns:
            if f.endswith(".wav"):
                by_spk.setdefault(spk, []).append(os.path.join(dp, f))
    if not by_spk:
        print("没找到 wav")
        return 1
    spk = max(by_spk, key=lambda k: len(by_spk[k]))
    files = sorted(by_spk[spk])
    print(f"speaker {spk}: {len(files)} 条")
    rng = random.Random(stable_seed("aishell", args.name, str(args.seed)))
    rng.shuffle(files)
    picked = files[: args.n]

    rows = []
    n_train = int(round(len(picked) * args.train_ratio))
    for i, p in enumerate(sorted(picked)):
        a = load_audio(p, sr=None)
        rows.append({
            "path": os.path.relpath(p, ROOT).replace("\\", "/"),
            "sha256": sha256_file(p), "dur": round(a.duration, 3), "sr": a.sr,
            "spk": spk, "split": "train" if i < n_train else "test",
        })
    out = os.path.join(ROOT, "data", "manifests", f"{args.name}.jsonl")
    write_manifest(out, rows)
    print(f"-> {os.path.relpath(out, ROOT)}  sha256={manifest_sha256(out)[:12]}  "
          f"train={n_train} test={len(rows) - n_train} spk={spk}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
