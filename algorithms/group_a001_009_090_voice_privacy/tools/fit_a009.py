"""预训练 a009 的通用扰动（UFP）并落盘，避免 Web 首次请求现训（CPU 上要几分钟）。

用法：python tools/fit_a009.py [--train 20] [--steps 40] [--device cpu]
产物：checkpoints/a009/ufp_s<steps>_L<frame>_n<train>.npz（容器/服务启动时直接加载）
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.config import CONFIG  # noqa: E402
from src.core.io import load_audio, read_manifest  # noqa: E402
from src.plugins.a009.adapter import A009Adapter  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="libritts_subset")
    ap.add_argument("--train", type=int, default=CONFIG.enkidu_train_samples)
    ap.add_argument("--steps", type=int, default=CONFIG.enkidu_steps)
    ap.add_argument("--device", default=CONFIG.device)
    args = ap.parse_args()

    CONFIG.device = args.device
    CONFIG.enkidu_steps = args.steps
    CONFIG.enkidu_train_samples = args.train

    rows = read_manifest(os.path.join(ROOT, "data", "manifests", f"{args.manifest}.jsonl"))[: args.train]
    audios = [load_audio(os.path.join(ROOT, r["path"]), sr=16000) for r in rows]

    ad = A009Adapter(CONFIG)
    ad.load()
    if ad.load_ufp():
        print(f"[a009] 已有缓存：{ad.ufp_path()}")
        return 0
    meta = ad.fit(audios, tag=f"n{args.train}s{args.steps}")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"[a009] UFP 已保存：{ad.ufp_path()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
