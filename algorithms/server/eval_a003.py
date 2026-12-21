"""A003 多说话人批量评估。

直接复用生产代码路径 `A003Service.process`（和 HTTP 端点完全同一条流程），
逐条跑防御，把每条的结果追加到 CSV。

用法：
    python server/eval_a003.py --files data/test/1081_x.flac ... --out results/a003/multispeaker.csv
    # 支持多个进程并行（每个进程跑不同的 --files，追加到同一个 CSV 会被锁竞争，所以给各自的 --out，
    # 最后用 --merge 合并）
    python server/eval_a003.py --merge results/a003/multispeaker.csv part1.csv part2.csv ...
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import a003_service as S

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "results" / "a003" / "runs"
COLUMNS = [
    "speaker", "file", "seconds", "rounds", "repeat", "tau_d",
    "QI_before", "QI_after", "attack_before", "attack_after",
    "mask", "search_seconds", "total_seconds",
]


def run_one(svc: S.A003Service, f: Path, params: dict, out_csv: Path) -> dict:
    key = f.stem.split("_")[0] + "_" + f.stem.split("-")[-1]
    run_dir = RUNS_DIR / key
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    msg = svc.process(audio_path=f, original_name=f.name, params=params,
                      run_dir=run_dir, content_path=None)
    rep = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    row = {
        "speaker": f.stem.split("_")[0],
        "file": f.name,
        "seconds": rep["input"]["seconds"],
        "rounds": rep["parameters"]["rounds"],
        "repeat": rep["parameters"]["repeat"],
        "tau_d": rep["parameters"]["tau_d"],
        "QI_before": rep["result"]["QI_before"],
        "QI_after": rep["result"]["QI_after"],
        "attack_before": rep["result"]["attack_success_before"],
        "attack_after": rep["result"]["attack_success_after"],
        "mask": " ".join(f"{w}:{m}" for w, m in rep["result"]["sample_mask"]),
        "search_seconds": rep["timing"]["search_seconds"],
        "total_seconds": rep["timing"]["total_seconds"],
    }
    new = not out_csv.exists()
    with out_csv.open("a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"[{key}] {row['QI_before']:.4f} -> {row['QI_after']:.4f}  "
          f"attack {row['attack_before']}->{row['attack_after']}  "
          f"{row['total_seconds']:.0f}s  ({msg['message'][:40]}...)", flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", default=[])
    ap.add_argument("--out", default=str(ROOT / "results" / "a003" / "multispeaker.csv"))
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--tau_d", type=float, default=0.06)
    ap.add_argument("--merge", nargs="+", default=None, help="merge csv parts: --merge out part1 part2")
    args = ap.parse_args()

    if args.merge:
        out = Path(args.merge[0])
        parts = args.merge[1:]
        rows = []
        for p in parts:
            with open(p, newline="", encoding="utf-8-sig") as fh:
                rows.extend(csv.DictReader(fh))
        with out.open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"merged {len(rows)} rows -> {out}")
        return

    params = {"rounds": args.rounds, "repeat": args.repeat, "tau_d": args.tau_d}
    svc = S.A003Service()
    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    files = [Path(p) for p in args.files]
    if not files:
        files = [Path(x) for x in sorted((ROOT / "data" / "test").glob("*.flac"))][:0]
    for f in files:
        run_one(svc, f, params, out_csv)


if __name__ == "__main__":
    main()
