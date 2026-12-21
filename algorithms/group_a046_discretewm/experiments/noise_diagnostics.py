"""Read-only DCT-QIM vote ablation and analysis of the stage-two 20 dB failures."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
import tempfile

import numpy as np

from watermark import WatermarkPipeline
from watermark.baseline import (
    BANDS, MARKER, SAMPLE_RATE, _carrier, _frames, _packet, _read_wav, _write_wav,
)
from . import attacks
from .run import audio_features, get_segment, load_clips, payloads, stable_seed


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def stage2_analysis(stage2_csv, manifest):
    paths = {row["utterance_id"]: manifest.parent / row["path"] for row in read_rows(manifest)}
    rows = [r for r in read_rows(stage2_csv) if r["condition"] == "awgn_20db"]
    results = {"all": len(rows), "by_length": {}}
    for length in ("8", "32"):
        eligible = [r for r in rows if r["bits"] == length]
        failed = [r for r in eligible if r["payload_recovered"] != "1"]
        gates = Counter()
        combos = Counter()
        for row in failed:
            flags = []
            if row["marker_match"] != "True":
                flags.append("marker")
            if row["checksum_match"] != "True":
                flags.append("crc")
            if int(row["observed_slots"]) < int(row["packet_slots"]):
                flags.append("coverage")
            if float(row["minimum_vote_agreement"]) < .30 or "low_vote_agreement" in row["error_message"]:
                flags.append("low_vote")
            combos["+".join(flags)] += 1
            gates.update(flags)
        groups = {}
        for name, subset in (("passed", [r for r in eligible if r["payload_recovered"] == "1"]),
                             ("failed", failed)):
            feats = [audio_features(_read_wav(paths[r["sample"]])) for r in subset]
            groups[name] = {key: median(f[key] for f in feats) for key in feats[0]} if feats else {}
        results["by_length"][length] = {
            "trials": len(eligible), "failed": len(failed),
            "failed_with_exact_candidate": sum(r["candidate_bits"] == r["expected_bits"] for r in failed),
            "overlapping_failed_gates": dict(gates), "joint_failed_gates": dict(combos),
            "median_source_features": groups,
        }
    return results


def vote_evidence(source, length, strength, max_packets):
    packet_size = length + len(MARKER) + 8
    coefficients, positions = _frames(source, packet_size)
    if max_packets:
        selected = min(len(coefficients), max_packets * packet_size // len(BANDS))
        coefficients, positions = coefficients[:selected], positions[:selected]
    all_counts = np.zeros(packet_size, dtype=int)
    raw_votes = {}
    for weight_name in ("energy", "uniform"):
        totals = np.zeros(packet_size)
        weights = np.zeros(packet_size)
        for band_index, (group_a, group_b) in enumerate(BANDS):
            _, _, a, b, ratio, usable = _carrier(coefficients, group_a, group_b)
            if weight_name == "energy":
                reliability = np.sqrt(np.minimum(a[usable], b[usable]))
            else:
                reliability = np.ones(np.count_nonzero(usable))
            slot = positions[usable, band_index]
            vote = np.cos(np.pi * ratio[usable] / strength)
            np.add.at(totals, slot, vote * reliability)
            np.add.at(weights, slot, reliability)
            if weight_name == "energy":
                np.add.at(all_counts, slot, 1)
        bit_string = "".join("1" if v < 0 else "0" for v in totals)
        agreement = np.abs(totals) / np.maximum(weights, 1e-20)
        candidate = bit_string[len(MARKER):len(MARKER) + length]
        expected_crc = "".join(map(str, _packet(candidate)[-8:]))
        raw_votes[weight_name] = {
            "candidate_bits": candidate, "marker_match": int(bit_string.startswith(MARKER)),
            "crc_match": int(bit_string[-8:] == expected_crc), "complete_coverage": int(all(all_counts)),
            "min_agreement": float(agreement.min()), "slots_observed": int(np.count_nonzero(all_counts)),
            "opportunities": len(coefficients) * len(BANDS),
        }
    return raw_votes


def ablation(clips, strengths, trials, label, rows):
    with tempfile.TemporaryDirectory(prefix="a046-votes-") as temp:
        root = Path(temp)
        source, marked, attacked = (root / name for name in ("original.wav", "marked.wav", "attacked.wav"))
        for path, clip in clips:
            segment, offset = get_segment(_read_wav(path), "full", 0)
            _write_wav(source, segment)
            for strength in strengths:
                baseline = WatermarkPipeline(strength=strength)
                for length in (8, 32):
                    first = True
                    for trial, _, key, bits in payloads(9091, clip["sample"], length, "full", trials, False):
                        common = {**clip, "analysis_set": label, "bits": length, "strength": strength,
                                  "trial": trial, "payload_seed": key, "start_sample": offset,
                                  **audio_features(segment)}
                        keys = []
                        if first:
                            keys.append(("unmarked", segment, None))
                            first = False
                        try:
                            baseline.embed(source, marked, bits)
                        except ValueError as exc:
                            rows.append({**common, "condition": "gaussian20", "status": "embed_failed",
                                         "expected_bits": bits, "error": str(exc)})
                        else:
                            seed = stable_seed(9091, clip["sample"], length, trial, "awgn")
                            attack = attacks.plan("gaussian20", seed)
                            attacks.apply(attack, marked, attacked)
                            keys.append(("gaussian20", _read_wav(attacked), seed))
                        for condition, signal, attack_seed in keys:
                            for limit in (1, 2, 4, None):
                                for weight, base in vote_evidence(signal, length, strength, limit).items():
                                    for threshold in (.20, .25, .30, .35, .40):
                                        passed = (base["marker_match"] and base["crc_match"] and
                                                  base["complete_coverage"] and base["min_agreement"] >= threshold)
                                        control = condition == "unmarked"
                                        candidate = base["candidate_bits"]
                                        rows.append({
                                            **common, "condition": condition, "max_repeats": limit or "all",
                                            "weight": weight, "threshold": threshold, "attack_seed": attack_seed,
                                            "expected_bits": "" if control else bits, **base, "status": "decoded",
                                            "candidate_ber": None if control else sum(a != b for a, b in zip(candidate, bits)) / length,
                                            "valid": int(passed), "complete": None if control else int(passed and candidate == bits),
                                        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2", type=Path, required=True)
    parser.add_argument("--stage2-manifest", type=Path, required=True)
    parser.add_argument("--test", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stats = stage2_analysis(args.stage2, args.stage2_manifest)
    (args.out / "stage2_noise_causes.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    rows = []
    ablation(load_clips([args.stage2_manifest], split="val"), (.20, .28, .42), 5, "validation", rows)
    ablation(load_clips(args.test, split="test", per_speaker=1), (.28,), 3, "held_out_test", rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.out / "vote_ablation.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Stage-two AWGN rows: {stats['all']}; vote-ablation records: {len(rows)}")


if __name__ == "__main__":
    main()
