"""Check historical counts without the source recordings or image corpus."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def exact(records, expected, key="ExactRecovery"):
    actual = sum(r[key] == "True" for r in records), len(records)
    if actual != expected:
        raise ValueError((actual, expected))
    print(f"{actual[0]}/{actual[1]}")


if __name__ == "__main__":
    gain = rows("sqam_gain_compensation/gain_results.csv")
    pairs = {}
    for r in gain:
        if float(r["TrueGain"]) == 1:
            continue
        k = tuple(r[x] for x in ("Audio", "Alpha", "Format", "TrueGain"))
        pair = pairs.setdefault(k, {})
        if r["Mode"] in pair or r["Status"] != "Completed":
            raise ValueError(k)
        pair[r["Mode"]] = r
    for mode, count in (("Baseline", 0), ("Improved", 399)):
        print(mode)
        exact([p[mode] for p in pairs.values()], (count, 400))
    tests = rows("sqam_full_robustness/robustness_results.csv")
    print("No attack")
    exact([r for r in tests if r["Attack"] == "None"], (40, 40))
    for alpha, count in ((0.25, 34), (1.0, 55)):
        print("Attacks, alpha =", alpha)
        exact([r for r in tests if r["Attack"] != "None" and float(r["Alpha"]) == alpha], (count, 540))
    sizes = rows("sqam_size_threshold_experiment/size_threshold_results.csv")
    print("Capacity feasible")
    exact([r for r in sizes if r["Status"] == "Completed"], (1206, 1206))
    if len(sizes) != 1566 or sum(r["Status"] == "InsufficientCapacity" for r in sizes) != 360:
        raise ValueError("Capacity counts changed")
    print("Secret sharing")
    exact(rows("paper_security_experiment/recovery_results.csv"), (54, 54), "Exact")
