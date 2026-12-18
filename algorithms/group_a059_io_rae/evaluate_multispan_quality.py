"""Measure speech quality on the playable multi-interval WAV carriers."""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median

from pesq import pesq
from pystoi import stoi

from evaluate_audio_quality import _signal_metrics, floats
from evaluate_reversible_attenuation import CONDITIONS, EVALUATION, _audio_variants


def evaluate(evaluation, output):
    manifest = evaluation / "multispan_alignment" / "manifest.json"
    cases = json.loads(manifest.read_text(encoding="utf-8"))["cases"]
    rows = []
    for case in cases:
        original = (evaluation / case["cohort"] / f"{case['id']}.wav").read_bytes()
        checksum = sha256(original).hexdigest()
        if checksum != case["source_sha256"]:
            raise ValueError(f"WAV manifest mismatch for {case['id']}")
        reference = floats(original)
        for condition, playback, recovery in _audio_variants(case, original):
            # The baseline waveform also represents exact recovery, verified for every protected carrier.
            candidate = floats(playback)
            rows.append({"id": case["id"], "cohort": case["cohort"], "condition": condition,
                         "carrier_mode": recovery["carrier_mode"] if recovery else None,
                         "original_sha256": checksum, "wav_identical": playback == original,
                         **_signal_metrics(reference, candidate),
                         "stoi": float(stoi(reference, candidate, 16000, extended=False)),
                         "pesq_wb": float(pesq(16000, reference, candidate, "wb"))})

    summary = {"manifest_sha256": sha256(manifest.read_bytes()).hexdigest(), "sample_rate_hz": 16000,
               "samples": len(cases), "scope": "each playable carrier compared with the clean reference",
               "stoi_package": version("pystoi"), "pesq_package": version("pesq"), "conditions": {}}
    for condition in CONDITIONS:
        group = [row for row in rows if row["condition"] == condition]
        stats = {"samples": len(group), "byte_identical_wav": sum(row["wav_identical"] for row in group)}
        for field in ("snr_db", "si_sdr_db", "stoi", "pesq_wb"):
            values = [row[field] for row in group if row[field] is not None]
            stats[field] = {"min": min(values), "median": median(values), "max": max(values)} if values else None
        summary["conditions"][condition] = stats
    output.mkdir(parents=True, exist_ok=False)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION)
    parser.add_argument("--output", type=Path, default=EVALUATION / "multispan_quality")
    args = parser.parse_args()
    evaluate(args.evaluation, args.output)
