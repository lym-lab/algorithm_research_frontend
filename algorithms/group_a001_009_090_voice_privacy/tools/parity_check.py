"""与冻结基线比容差。超差即失败，不允许改基线文件。

python tools/parity_check.py --baseline results/baseline/a001.json [--run results/runs/xxx]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TOL = {  # 指标 -> (容差, 方向)：abs=绝对差；rel=只允许变慢 20%
    "snr_db": (0.3, "abs"),
    "pesq": (0.05, "abs"),
    "stoi": (0.05, "abs"),
    "asr_wer": (0.02, "abs"),
    "keep_rate": (0.05, "abs"),
    "sim_orig_vs_protected": (0.05, "abs"),
    "protect_elapsed_s_mean": (0.20, "rel"),
}


def latest_run(slug: str = "a001", exp: str | None = None) -> str | None:
    """取最近一个**真的写了 metrics.json**、且 exp 匹配的 run。

    以前只按目录名排序取最后一个：失败中断的 run（只有 cmd/config/env）会让
    `make parity` 直接 exit 2，或者抓到 matrix run 去和 paper_table 基线比。
    """
    base = os.path.join(ROOT, "results", "runs")
    if not os.path.isdir(base):
        return None
    cands = []
    for d in sorted(os.listdir(base)):
        if slug not in d:
            continue
        p = os.path.join(base, d, "metrics.json")
        if not os.path.exists(p):
            continue
        if exp:
            try:
                if json.load(open(p, encoding="utf-8")).get("exp") != exp:
                    continue
            except Exception:  # noqa: BLE001
                continue
        cands.append(os.path.join(base, d))
    return cands[-1] if cands else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="results/baseline/a001.json")
    ap.add_argument("--run", default="")
    args = ap.parse_args()

    bpath = args.baseline if os.path.isabs(args.baseline) else os.path.join(ROOT, args.baseline)
    if not os.path.exists(bpath):
        print(f"no baseline at {bpath}; 先跑 make freeze")
        return 2
    base = json.load(open(bpath, encoding="utf-8"))

    run_dir = args.run or latest_run(slug=base.get("slug", "a001"), exp=base.get("exp"))
    if not run_dir or not os.path.exists(os.path.join(run_dir, "metrics.json")):
        print("no run to compare（需要一个写了 metrics.json 的 run；失败中断的 run 不算）")
        return 2
    cur = json.load(open(os.path.join(run_dir, "metrics.json"), encoding="utf-8"))

    if cur.get("manifest_sha256") != base.get("manifest_sha256"):
        print(f"[WARN] manifest 不同: {cur.get('manifest_sha256')} vs {base.get('manifest_sha256')}")

    bad = 0
    compared = 0
    missing: list[str] = []
    for k, (tol, kind) in TOL.items():
        b = (base.get("metrics") or {}).get(k)
        c = (cur.get("metrics") or {}).get(k)
        if b is None and c is None:
            continue  # 两边都没有：该方法本来就没这个指标（如 a001 无 detect_rate）
        if b is None or c is None:
            missing.append(k)
            continue
        delta = abs(float(c) - float(b))
        ok = (delta <= tol) if kind == "abs" else (float(c) <= float(b) * (1 + tol))
        print(f"{'OK  ' if ok else 'FAIL'} {k:24s} base={b} cur={c} |Δ|={delta:.4f} tol={tol}"
              f"{'' if kind == 'abs' else ' (只允许变慢)'}")
        bad += 0 if ok else 1
        compared += 1

    if missing:
        print(f"[WARN] 只出现在一边、无法比较的指标: {missing}")
    if compared == 0:
        print("FAIL: 没有任何可比较的指标——空转通过比失败更危险（§5.6）")
        return 2
    print(f"\n{'PARITY OK' if bad == 0 else f'{bad} metric(s) out of tolerance'}  "
          f"({os.path.relpath(run_dir, ROOT)}, {compared} 项指标)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
