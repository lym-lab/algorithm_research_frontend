"""Local acceptance audit; never treats A-reported metrics as B measurements."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import csv
import platform

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from n038b.a48 import synthetic_self_check, verify_handoff
from n038b.metrics import summarize


def main():
    handoff, _ = verify_handoff()
    report = synthetic_self_check()
    report["environment"] = {"python": sys.version, "numpy": np.__version__, "platform": platform.platform()}
    with (handoff / "paired_main.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads((handoff / "main_summary.json").read_text(encoding="utf-8"))
    conditions = {}
    for group in sorted({row["group"] for row in rows}):
        selected = [row for row in rows if row["group"] == group]
        errors, bits = sum(int(row["errors"]) for row in selected), sum(int(row["bits"]) for row in selected)
        for row in selected:
            if int(row["tp"]) + int(row["tn"]) + int(row["fp"]) + int(row["fn"]) != int(row["bits"]):
                raise ValueError("Unbalanced confusion counts")
            if not np.isclose(float(row["ber"]), int(row["errors"]) / int(row["bits"]), atol=1e-14):
                raise ValueError("BER and integer counts disagree")
        expected = summary["conditions"][group]
        conditions[group] = {"role": "A_reported_only_arithmetic_verified_not_audio_replay",
                             "seed_count": len(selected), "errors": errors, "bits": bits,
                             "pooled_ber": errors / bits,
                             "seed_statistics": summarize([float(row["ber"]) for row in selected]),
                             "summary_counts_match": (errors, bits) == (expected["errors"], expected["bits"])}
    report["A_reported_conditions"] = conditions
    report["missing_for_paired_reproduction"] = [
        "partitions_v1.json with partition_id record-group-v1-dd0fb50d7079",
        "prepared_audio_manifest.json with dataset_id n038-41-50e81ab97663d2ae",
        "prepared-audio conversion settings, versions and hashes",
        "training/model-selection/full-validation segment and payload generation code",
        "environment versions for reference waveform hash differences",
    ]
    destination = Path(__file__).resolve().parents[1] / "results/a48_acceptance.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"predictions_match": report["all_prediction_hashes_match"],
                      "waveform_hashes_match": report["all_marked_hashes_match"],
                      "A_reported_conditions": conditions}, indent=2))


if __name__ == "__main__":
    main()
