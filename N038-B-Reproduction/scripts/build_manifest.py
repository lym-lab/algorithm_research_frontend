from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from n038b.manifest import write_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = write_manifest(args.raw, args.output)
    statuses: dict[str, int] = {}
    for row in rows:
        statuses[str(row["status"])] = statuses.get(str(row["status"]), 0) + 1
    print(f"wrote {len(rows)} rows to {Path(args.output).resolve()}")
    print(statuses)


if __name__ == "__main__":
    main()

