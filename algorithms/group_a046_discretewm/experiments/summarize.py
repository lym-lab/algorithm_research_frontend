"""Aggregate trial metrics without dropping failures or pooling repeated speakers."""

from __future__ import annotations

import argparse
from collections import defaultdict, Counter
import csv
import json
from pathlib import Path
import statistics

import numpy as np

from .attacks import PAPER, CONTROL

GROUP = ("protocol", "backend", "official_subset", "strength", "length_request_s", "bits", "condition")
REPORT_METRICS = ("candidate_ber", "bit_accuracy", "decoded_known_ber", "erasure_rate", "snr_db",
                  "pesq_wb", "embed_ms", "extract_ms", "embed_rtf", "extract_rtf", "minimum_vote")


def number(value):
    if value in ("", None):
        return None
    if value in ("True", "False"):
        return int(value == "True")
    return float(value)


def values(rows, key):
    return [value for r in rows if (value := number(r.get(key))) is not None]


def mean(numbers):
    return statistics.fmean(numbers) if numbers else None


def cluster_interval(rows, key, seed=20261217, repetitions=1000):
    """Percentile cluster bootstrap of the trial-weighted ratio."""
    buckets = defaultdict(list)
    for row in rows:
        value = number(row.get(key))
        if row["speaker_id"] and value is not None:
            buckets[row["official_subset"], row["speaker_id"]].append(value)
    if len(buckets) < 2:
        return None, None
    it = sorted(buckets.items())
    sums = np.array([sum(bucket) for _, bucket in it])
    sizes = np.array([len(bucket) for _, bucket in it])
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(sizes), size=(repetitions, len(sizes)))
    estimates = sums[samples].sum(axis=1) / sizes[samples].sum(axis=1)
    return tuple(float(i) for i in np.quantile(estimates, (.025, .975)))


def describe(rows, bootstrap):
    conditions = {row["condition"] for row in rows}
    control = conditions == {CONTROL}
    marked = [] if control else rows
    statuses = Counter(row["status"] for row in rows)
    complete = sum(row.get("complete_recovery") == "1" for row in marked)
    total_seconds = sum(values(marked, "duration_s"))
    decoded = values(marked, "candidate_ber")
    rates = {key: mean(values(rows, key)) for key in REPORT_METRICS}
    clean = [r for r in marked if r["condition"] == "clean"]
    clean_failures = sum(r["complete_recovery"] != "1" for r in clean)
    embedded = sum(r["embedded"] == "1" for r in marked)
    defined_bits = sum(len(r.get("decoded_bits", "").replace("?", "")) for r in marked)
    requested_bits = sum(int(r["bits"]) for r in marked)
    rollup = {
        "attempts": len(rows), "utterances": len({row["sample"] for row in rows}),
        "speakers": len({(r["official_subset"], r["speaker_id"]) for r in rows}),
        "embedded_count": embedded,
        "wav_embed_success_rate_all": embedded / len(marked) if marked else None,
        "clean_roundtrip_attempts": len(clean),
        "clean_roundtrip_failures": clean_failures if clean else None,
        "clean_roundtrip_failure_rate": clean_failures / len(clean) if clean else None,
        "defined_bit_coverage_all": defined_bits / requested_bits if requested_bits else None,
        "complete_count": complete if marked else None,
        "complete_recovery_rate_all": complete / len(marked) if marked else None,
        "candidate_ber_measured": len(decoded),
        "candidate_ber_coverage": len(decoded) / len(marked) if marked else None,
        "conservative_loss_all": (sum(number(r["loss_missing_as_error"]) if r["loss_missing_as_error"] else 1
                                      for r in marked) / len(marked)) if marked else None,
        "crc_success_measured": mean(values(rows, "crc_match")),
        "packet_checked": len(values(rows, "packet_valid")),
        "packet_valid_rate_measured": mean(values(rows, "packet_valid")),
        "false_accept_checked": len(values(rows, "false_accept")),
        "false_accept_rate": mean(values(rows, "false_accept")),
        "capacity_short_rate": statuses["capacity_short"] / len(rows),
        "capacity_signal_rate": statuses["capacity_signal"] / len(rows),
        "source_short_rate": statuses["source_too_short"] / len(rows),
        "unsupported_rate": (statuses["unsupported_payload"] + statuses["unsupported_duration"]) / len(rows),
        "execution_error_rate": statuses["error"] / len(rows),
        "requested_bps_pooled_available": sum(int(r["bits"]) for r in marked if r["duration_s"]) / total_seconds
        if total_seconds else None,
        "embedded_bps_pooled": sum(int(r["bits"]) for r in marked if r["embedded"] == "1") / total_seconds if total_seconds else None,
        "recovered_bps_pooled": sum(int(r["bits"]) for r in marked if r["complete_recovery"] == "1") / total_seconds if total_seconds else None,
        "pesq_measured": len(values(rows, "pesq_wb")),
        "snr_measured": len(values(rows, "snr_db")),
        "embed_ms_measured": len(values(rows, "embed_ms")),
        "extract_ms_measured": len(values(rows, "extract_ms")),
        "embed_ms_p50": statistics.median(delays) if (delays := values(rows, "embed_ms")) else None,
        "embed_ms_p95": float(np.quantile(delays, .95)) if delays else None,
        "extract_ms_p50": statistics.median(delays) if (delays := values(rows, "extract_ms")) else None,
        "extract_ms_p95": float(np.quantile(delays, .95)) if delays else None,
        "all_statuses": json.dumps(statuses, sort_keys=True),
        **rates,
    }
    if bootstrap:
        if marked:
            boot_rows = [dict(row, complete_recovery=row["complete_recovery"] or "0") for row in rows]
            lo, hi = cluster_interval(boot_rows, "complete_recovery")
        else:
            lo, hi = cluster_interval(rows, "false_accept")
        rollup.update(cluster_ci95_low=lo, cluster_ci95_high=hi)
    return rollup


def load(paths):
    rows = []
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows.extend(csv.DictReader(source))
    if not rows:
        raise ValueError("No experiment rows.")
    return rows


def write_group(path, rows, keys, bootstrap=False):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output = [dict(zip(keys, labels), **describe(group, bootstrap))
              for labels, group in sorted(groups.items())]
    write_csv(path, output)
    return output


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8-sig", newline="") as target:
            out = csv.DictWriter(target, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)


def paper_average(path, rows):
    """Collapse RS halves first, then weight the eight paper conditions equally."""
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["protocol"] not in ("paper_protocol", "wavmark_public_fixed_window") or row["condition"] not in PAPER:
            continue
        key = tuple(row[name] for name in GROUP[:-1])
        grouped[key][row["attack_family"]].append(row)
    output = []
    for combo, families in sorted(grouped.items()):
        summaries = [describe(entries, False) for entries in families.values()]
        availability = [sub["candidate_ber_coverage"] for sub in summaries]
        conditional = [sub["candidate_ber"] for sub in summaries if sub["candidate_ber"] is not None]
        output.append({
            **dict(zip(GROUP[:-1], combo)), "families": len(families),
            "conditional_candidate_ber": mean(conditional) if len(conditional) == len(families) == 8 else None,
            "candidate_coverage_mean": mean(availability),
            "conservative_loss_mean": mean([sub["conservative_loss_all"] for sub in summaries]),
            "complete_recovery_mean": mean([sub["complete_recovery_rate_all"] for sub in summaries]),
        })
    write_csv(path, output)


def capacity_envelope(path, rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["protocol"].startswith("capacity_") and row["condition"] == "clean" and row["payload_kind"] == "random":
            grouped[tuple(row[k] for k in ("protocol", "official_subset", "sample", "speaker_id", "length_request_s", "strength"))].append(row)
    output = []
    for key, trials in sorted(grouped.items()):
        widths = sorted({int(row["bits"]) for row in trials})
        robust = [bits for bits in widths if all(row["complete_recovery"] == "1" for row in trials if int(row["bits"]) == bits)]
        any_pass = [int(row["bits"]) for row in trials if row["complete_recovery"] == "1"]
        seconds = next(iter(values(trials, "duration_s")), None)
        output.append({
            **dict(zip(("protocol", "official_subset", "sample", "speaker_id", "length_request_s", "strength"), key)),
            "duration_s": seconds, "max_tested_bits_all_trials": max(robust, default=0),
            "max_tested_bits_any_trial": max(any_pass, default=0),
            "max_all_trials_bps": max(robust, default=0) / seconds if seconds else None,
        })
    write_csv(path, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = load(args.results)
    dimensions = tuple(key for key in ("position_mode", "checkpoint_role") if any(key in row for row in rows))
    for row in rows:
        for key in dimensions:
            row.setdefault(key, "")
    group = (*GROUP, *dimensions)
    write_group(args.out / "by_condition.csv", rows, group, bootstrap=True)
    write_group(args.out / "by_speaker.csv", rows, (*group, "speaker_id"))
    write_group(args.out / "by_trial.csv", rows, (*group, "payload_kind", "trial"))
    paper_average(args.out / "paper_mean.csv", rows)
    capacity_envelope(args.out / "capacity_envelope.csv", rows)
    print(f"Summarized {len(rows)} real trial records into {args.out}")


if __name__ == "__main__":
    main()
