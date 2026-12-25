"""De-duplicate the SNR/PESQ grid produced by an earlier revision of
``run_experiments.py``.

The previous revision evaluated the TFJF-adaptive configuration once per
depth value and appended one row per depth, so every ``j`` carried five
identical ``TFJF-adaptive`` rows.  The adaptive configuration does not depend
on ``d``, therefore the rows are numerically identical and only the first
occurrence has to be kept.  This script performs exactly that reduction so the
CSV matches what the current ``run_experiments.py`` emits.

Usage
    python scripts/fix_grid_duplicates.py --csv results/snr_pesq_grid.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/snr_pesq_grid.csv")
    args = ap.parse_args()

    path = Path(args.csv)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows:
        print(f"[fix] empty csv, nothing to do: {path}")
        return

    seen = set()
    kept = []
    dropped = 0
    for r in rows:
        key = (r["j"], r["d"], r["method"])
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(r)

    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(kept)

    print(f"[fix] {path}: {len(rows)} -> {len(kept)} rows (dropped {dropped} duplicates)")


if __name__ == "__main__":
    main()
