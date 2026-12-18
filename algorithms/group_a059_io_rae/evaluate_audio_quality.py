"""Measure standard speech quality against the original held-out waveforms."""

import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median

import numpy as np
from pesq import pesq
from pystoi import stoi

from audio_privacy import decode_wav, protect, recover
from evaluate_heldout import samples
from evaluate_mfa import attenuate_interval
from evaluate_natural import FIXTURE_PASSWORD
from evaluate_paper_components import EVALUATION
from locate_phrase import padded_interval


def floats(wav):
    audio = decode_wav(wav)
    if audio.rate != 16000 or audio.channels != 1:
        raise ValueError("Quality evaluation expects mono 16 kHz audio")
    return np.frombuffer(audio.pcm, dtype="<i2").astype(np.float64) / 32768


def _signal_metrics(reference, test):
    if reference.shape != test.shape:
        raise ValueError("Quality metrics require equal-length, aligned audio")
    error = reference - test
    exact = not np.any(error)
    if exact:
        return {"pcm_identical": True, "snr_db": None, "si_sdr_db": None}
    signal_energy = np.dot(reference, reference)
    error_energy = np.dot(error, error)
    centered = reference - reference.mean()
    test_centered = test - test.mean()
    projected = centered * (np.dot(test_centered, centered) / np.dot(centered, centered))
    residual = test_centered - projected
    projected_energy = np.dot(projected, projected)
    distortion = np.dot(residual, residual)
    return {"pcm_identical": False, "snr_db": float(10 * np.log10(signal_energy / error_energy)),
            "si_sdr_db": float(10 * np.log10(projected_energy / distortion))
            if projected_energy > 0 and distortion > 0 else None}


def variants(wav, location):
    audio = decode_wav(wav)
    alignment = {"start": float(location["start_s"]), "end": float(location["end_s"])}
    start, end = padded_interval(audio, alignment, 0)
    padded_start, padded_end = padded_interval(audio, alignment, 100)
    muted, context = protect(wav, start, end, FIXTURE_PASSWORD)
    padded, _ = protect(wav, padded_start, padded_end, FIXTURE_PASSWORD)
    restored = recover(muted, context, FIXTURE_PASSWORD)
    assert restored == wav
    return {"alpha_30": attenuate_interval(audio, start, end, 30), "mute": muted,
            "mute_pad_100ms": padded, "restored": restored}


def read_locations(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["id"]: row for row in csv.DictReader(stream) if row["status"] == "located"}


def evaluate(manifest, location_table, output):
    locations = read_locations(location_table)
    rows = []
    for _, case, wav in samples(manifest):
        reference = floats(wav)
        for label, candidate in variants(wav, locations[case["id"]]).items():
            test = floats(candidate)
            if len(reference) != len(test):
                raise ValueError("A variant changed the original sample count")
            quality = {"stoi": float(stoi(reference, test, 16000, extended=False)),
                       "pesq_wb": float(pesq(16000, reference, test, "wb"))}
            if not all(np.isfinite(value) for value in quality.values()):
                raise ValueError(f"A metric failed for {case['id']} {label}")
            rows.append({"id": case["id"], "speaker": case["speaker"], "condition": label,
                         "original_wav_sha256": case["sha256"], "wav_identical": wav == candidate,
                         **_signal_metrics(reference, test), **quality})

    summary = {"samples": len(locations), "sample_rate_hz": 16000, "stoi_package": version("pystoi"),
               "pesq_package": version("pesq"), "pesq_mode": "wideband", "comparison": "each original waveform",
               "si_sdr": "orthogonal projection after subtracting sample means",
               "exact_match_db_policy": "infinite SNR and SI-SDR are recorded as null for exact PCM",
               "conditions": {}}
    for label in dict.fromkeys(row["condition"] for row in rows):
        group = [row for row in rows if row["condition"] == label]
        stats = {"samples": len(group), "byte_identical_wav": sum(row["wav_identical"] for row in group)}
        for metric in ("snr_db", "si_sdr_db", "stoi", "pesq_wb"):
            values = [row[metric] for row in group if row[metric] is not None]
            stats[metric] = {"median": median(values), "min": min(values), "max": max(values)} if values else None
        summary["conditions"][label] = stats
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=EVALUATION / "heldout" / "manifest.json")
    parser.add_argument("--locations", type=Path, default=EVALUATION / "heldout_results" / "locations.csv")
    parser.add_argument("--output", type=Path, default=EVALUATION / "audio_quality")
    args = parser.parse_args()
    evaluate(args.manifest, args.locations, args.output)
