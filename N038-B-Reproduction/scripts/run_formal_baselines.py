from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from n038b.experiments import run_baseline_file, write_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Role B baseline/attack experiments sequentially")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--attacks", default="configs/attacks.yaml")
    parser.add_argument("--raw", required=True)
    parser.add_argument("--output", default="results/formal_baselines.csv")
    parser.add_argument("--split", choices=["train", "validation", "test", "all"], default="test")
    parser.add_argument("--seed", type=int, default=3801)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--baseline-config", default="configs/baselines.yaml")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.attacks).read_text(encoding="utf-8"))
    baseline_config = yaml.safe_load(Path(args.baseline_config).read_text(encoding="utf-8"))
    grid = [("none", 0.0)]
    for name, values in config["attacks"].items():
        grid.extend((name, float(value)) for value in values)
    with Path(args.manifest).open(encoding="utf-8-sig") as stream:
        sources = list(csv.DictReader(stream))
    rows = []
    for source in sources:
        if args.split != "all" and source["split"] != args.split:
            continue
        if source["status"] not in {"ready", "needs_conversion", "needs_ffmpeg"}:
            continue
        path = Path(args.raw) / Path(source["relative_path"])
        rows.extend(run_baseline_file(path, grid, seed=args.seed, ffmpeg=args.ffmpeg, baseline_config=baseline_config))
        write_rows(rows, args.output)  # checkpoint after every recording
        print(f"completed {source['source_id']}: cumulative rows={len(rows)}")


if __name__ == "__main__":
    main()

