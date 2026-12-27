"""合并多个分片（`--skip`/`--limit`）的 a001 `evaluate.py` 评测结果。

用于 4090 GPU 上多卡/多进程并行跑全量 6,647 条测试集后，按 sample id 去重合并并重算全局均值。

用法：
    python tools/merge_a001_shards.py \\
        --runs results/runs/*_a001_paper_table_shard* \\
        --out  results/runs/merged_a001_full/metrics.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core.metrics import mean  # noqa: E402


def _clean(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return None if not np.isfinite(f) else round(f, 4)


def merge_runs(run_paths: list[str]) -> dict:
    by_id: dict[int, dict] = {}
    manifests = set()
    shas = set()
    sources = []

    for rp in run_paths:
        mp = os.path.join(rp, "metrics.json") if os.path.isdir(rp) else rp
        if not os.path.exists(mp):
            raise FileNotFoundError(f"缺 metrics.json: {mp}")
        d = json.load(open(mp, encoding="utf-8"))
        if d.get("manifest"):
            manifests.add(d["manifest"])
        if d.get("manifest_sha256"):
            shas.add(d["manifest_sha256"])
        sources.append(mp)
        for s in d.get("samples", []):
            by_id[int(s["id"])] = s

    if len(shas) > 1:
        raise ValueError(f"分片来自不同 manifest_sha256，禁止合并: {sorted(shas)}")

    samples = [by_id[k] for k in sorted(by_id)]
    if not samples:
        raise RuntimeError("没有任何样本可合并")

    ids = [int(s["id"]) for s in samples]
    expected = set(range(min(ids), max(ids) + 1))
    missing_ids = sorted(expected - set(ids))

    metrics = {
        "snr_db": _clean(mean([s.get("snr_db") for s in samples])),
        "pesq": _clean(mean([s.get("pesq") for s in samples])),
        "stoi": _clean(mean([s.get("stoi") for s in samples])),
        "asr_wer": _clean(mean([s.get("asr_wer") for s in samples])),
        "asr_wer_pct": _clean(mean([s.get("asr_wer_pct") for s in samples])),
        "whisper_wer": _clean(mean([s.get("whisper_wer") for s in samples])),
        "sim_orig_vs_protected": _clean(mean([s.get("sim_orig_vs_protected") for s in samples])),
        "protect_elapsed_s_mean": _clean(mean([s.get("protect_elapsed_s") for s in samples])),
        "rtf": _clean(mean([
            s["protect_elapsed_s"] / max(s["dur"], 1e-6)
            for s in samples if s.get("protect_elapsed_s") is not None and s.get("dur")
        ])),
        "dur_mean": _clean(mean([s.get("dur") for s in samples])),
    }
    return {
        "exp": "paper_table",
        "merged_from": sources,
        "manifest": next(iter(manifests), ""),
        "manifest_sha256": next(iter(shas), ""),
        "n": len(samples),
        "id_range": [min(ids), max(ids)],
        "missing_ids": missing_ids,
        "metrics": metrics,
        "samples": samples,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="分片 run 目录或 metrics.json 路径（支持通配符）")
    ap.add_argument("--out", required=True, help="合并后的 metrics.json 输出路径")
    args = ap.parse_args()

    expanded = []
    for pat in args.runs:
        hits = sorted(glob.glob(pat))
        expanded.extend(hits if hits else [pat])

    merged = merge_runs(expanded)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    print(f"merged {len(expanded)} shards -> n={merged['n']} (missing={len(merged['missing_ids'])})")
    print(json.dumps(merged["metrics"], ensure_ascii=False, indent=2))
    print("->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
