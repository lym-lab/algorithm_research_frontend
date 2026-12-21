"""按音色距离选择 proxy 参考歌手 x_r(论文 §4.1:取嵌入空间中距被保护歌手最远者)。

用法:python tools/select_proxy.py --protect-voc <被保护歌手人声wav> \
     --candidates <目录或多个wav> [--out chosen.json]
输出:每个候选的余弦距离排序与最优选择。
"""
import argparse
import json
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import SISMetric  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protect-voc", required=True)
    ap.add_argument("--candidates", required=True, nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    sis = SISMetric(backend="resnetse")
    base = sis.embed_path(args.protect_voc)

    cands = []
    for c in args.candidates:
        p = Path(c)
        wavs = sorted(p.glob("*_voc.wav")) if p.is_dir() else [p]
        cands += wavs

    rows = []
    for w in cands:
        emb = sis.embed_path(w)
        sim = torch.cosine_similarity(base, emb).item()
        rows.append({"candidate": str(w), "cos_sim": round(sim, 4),
                     "distance": round(1 - sim, 4)})
    rows.sort(key=lambda r: r["distance"], reverse=True)
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"最优 proxy(音色最远): {rows[0]['candidate']}")
    if args.out:
        Path(args.out).write_text(json.dumps(
            {"chosen": rows[0], "all": rows}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
