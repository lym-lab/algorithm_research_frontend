"""冻结基线：把某个 run 的关键指标写成 results/baseline/a001.json（禁止事后改，只能新增版本）。"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/runs/<dir>")
    ap.add_argument("--out", default="", help="默认 results/baseline/<slug>.json；已存在则拒绝（只能新增版本）")
    ap.add_argument("--slug", default="", help="默认取 metrics.json 里的 slug")
    ap.add_argument("--force", action="store_true", help="明确覆盖（需在 §13 记一笔）")
    args = ap.parse_args()

    run_dir = args.run if os.path.isabs(args.run) else os.path.join(ROOT, args.run)
    mpath = os.path.join(run_dir, "metrics.json")
    if not os.path.exists(mpath):
        print(f"missing {mpath}")
        return 1
    m = json.load(open(mpath, encoding="utf-8"))
    slug = args.slug or m.get("slug") or "a001"
    out = {
        "slug": slug,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_run": os.path.relpath(run_dir, ROOT).replace("\\", "/"),
        "exp": m.get("exp"),
        "manifest": m.get("manifest"),
        "manifest_sha256": m.get("manifest_sha256"),
        "fingerprint": m.get("fingerprint"),
        "config_hash": m.get("config_hash"),
        "metrics": m.get("metrics"),
        "conditions": m.get("conditions"),
    }
    out_path = args.out or os.path.join("results", "baseline", f"{slug}.json")
    out_path = out_path if os.path.isabs(out_path) else os.path.join(ROOT, out_path)
    if os.path.exists(out_path) and not args.force:
        # §5.6：基线只能新增版本，不允许原地改——否则"超差就改基线"永远能过
        print(f"baseline 已存在：{out_path}\n若要新版本，加 --out results/baseline/{slug}_v2.json")
        return 2
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"baseline -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
