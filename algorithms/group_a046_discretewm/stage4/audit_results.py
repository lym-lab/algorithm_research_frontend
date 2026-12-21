"""Recalculate the fourth-stage headlines and check row-level invariants."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

from experiments.summarize import cluster_interval
from .matched import KEYS, read, write


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def bit_error(expected, received):
    verify(bool(expected) and len(expected) == len(received), "Unexpected payload length.")
    return sum(a != b for a, b in zip(expected, received)) / len(expected)


def dense_results(rows, result_dir):
    metrics = []
    for name in ("fixed", "coarse", "dense_fallback"):
        group = [row for row in rows if row["decoder"] == name]
        marked = [row for row in group if row["expected"]]
        controls = [row for row in group if not row["expected"]]
        verify(len({(r["sample"], r["width"], r["kind"]) for r in group}) == len(group),
               f"Duplicate dense trial: {name}")
        low, high = cluster_interval(marked, "complete")
        metrics.append(dict(decoder=name, planned=len(marked),
                            complete=sum(int(r["complete"]) for r in marked),
                            controls=len(controls), false_accepts=sum(int(r["false_accept"]) for r in controls),
                            candidate_ber=mean(float(r["candidate_ber"]) for r in marked if r["candidate_ber"]),
                            erasure=mean(float(r["erasure_rate"]) for r in marked if r["erasure_rate"]),
                            median_search_ms=median(float(r["search_ms"]) for r in marked if r["search_ms"]),
                            speaker_ci_low=low, speaker_ci_high=high))
    write(result_dir / "sync_dense_summary.csv", metrics)
    return metrics


def audit(docs):
    results, research = docs / "results", docs / "research"
    matched = read(results / "matched_trials.csv")
    paired = {}
    aggregates = {}
    for backend in ("baseline", "wavmark"):
        rows = [r for r in matched if r["backend"] == backend]
        keys = {tuple(r[key] for key in KEYS) for r in rows}
        verify(len(rows) == len(keys), f"Duplicate paired case: {backend}")
        paired[backend] = keys
        marked = [r for r in rows if r["expected_bits"]]
        verify(all(not int(r["complete_recovery"]) or
                   (r["embedded"] == "1" and r["expected_bits"] == r["decoded_bits"]) for r in marked),
               f"Invalid successful marked row: {backend}")
        aggregates[backend] = dict(marked=len(marked), embedded=sum(int(r["embedded"]) for r in marked),
                                   complete=sum(int(r["complete_recovery"]) for r in marked),
                                   controls=len(rows) - len(marked))
    verify(paired["baseline"] == paired["wavmark"], "Unmatched algorithm trial keys.")

    learned = read(research / "wav_validation.csv")
    ablation = read(research / "carrier_ablation.csv")
    for rows, key in ((learned, "recovered"), (ablation, "decoded")):
        for row in rows:
            ber = bit_error(row["expected"], row[key])
            verify(abs(ber - float(row["ber"])) < 1e-12 and int(row["complete"]) == (ber == 0),
                   f"Learned metric mismatch: {row['sample']}")
    run = json.loads((research / "run.json").read_text())
    train, val, test = map(set, run["speakers"])
    verify(not (train & val or train & test or val & test), "Learned speaker overlap.")
    nearest = [r for r in learned if (r["cohort"], r["method"]) == ("heldout", "nearest")]
    by_condition = {}
    for name in ("clean", "gaussian20"):
        selected = [r for r in nearest if r["condition"] == name]
        by_condition[name] = [sum(int(r["complete"]) for r in selected), len(selected)]

    sync = read(results / "sync_trials.csv")
    rate = {}
    for row in sync:
        expected, accepted = row["expected_bits"], row["verified_watermark"]
        if accepted:
            verify(row["marker_match"] == row["crc_match"] == "True", "Accepted sync without marker and CRC.")
        if expected:
            verify(int(row["complete"]) == (expected == accepted), "Invalid synchronized success state.")
        if row["study_split"] == "heldout" and expected and row["attack"] != "clean":
            count = rate.setdefault(row["method"], [0, 0])
            count[0] += int(row["complete"])
            count[1] += 1
    return dict(matched_pairs=len(paired["baseline"]), matched=aggregates,
                learned_rows=len(learned), learned_nearest_recovered=by_condition,
                ablation_rows=len(ablation), heldout_edited_sync=rate,
                sync_rows=len(sync), dense=dense_results(read(results / "sync_dense_stress.csv"), results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True)
    output = audit(parser.parse_args().docs)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
