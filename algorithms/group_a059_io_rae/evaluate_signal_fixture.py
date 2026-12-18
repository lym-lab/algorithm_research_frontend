"""Verify coefficient extraction, inverse signal reconstruction, and exact WAV recovery."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audio_carrier import CHUNK_HEADER, as_riff, unique_chunk
from audio_privacy import Audio, decode_wav, encode_wav, interval_frames
from evaluate_heldout import samples
from evaluate_paper_components import EVALUATION
from locate_phrase import padded_interval
from reversible_signal_fixture import payload_size, seal_fixture, unseal_fixture


PASSWORD = "diagnostic-fixture-only-2026"
MAX_CHANGE = 128


def _reject(expected, function, *args):
    try:
        function(*args)
    except ValueError as exc:
        if expected not in str(exc):
            raise
    else:
        raise AssertionError(f"Unexpected success in {function.__name__}")


def _regressions():
    pcm = np.full(8001, -43, dtype="<i2").tobytes()
    audio = Audio(16000, 1, len(pcm) // 2, pcm)
    plain = encode_wav(audio, pcm)
    metadata = CHUNK_HEADER.pack(b"JUNK", 3) + b"tag\x00"
    tagged = as_riff(plain[8:12] + metadata + plain[12:] + metadata)
    carrier, _ = seal_fixture(tagged, 5, 128, 5, PASSWORD, MAX_CHANGE)
    assert unseal_fixture(carrier, PASSWORD) == tagged
    _reject("authentication", unseal_fixture, carrier, "wrong-fixture-password")
    damage = bytearray(carrier)
    data_end = unique_chunk(carrier, b"data")[3]
    damage[data_end - 1] ^= 2
    _reject("checksum", unseal_fixture, bytes(damage), PASSWORD)
    _reject("RIFF", unseal_fixture, carrier[:-1], PASSWORD)
    _reject("window", seal_fixture, tagged, 8000, 128, 5, PASSWORD, MAX_CHANGE)
    peak = encode_wav(audio, np.full(audio.frames, 32767, dtype="<i2").tobytes())
    _reject("clip", seal_fixture, peak, 0, 128, 1, PASSWORD, MAX_CHANGE)
    fallback, _ = seal_fixture(tagged, 0, 4000, 5, PASSWORD, MAX_CHANGE, allow_overflow=True)
    assert len(fallback) > len(tagged) and unseal_fixture(fallback, PASSWORD) == tagged
    _reject("authentication", unseal_fixture, fallback, "wrong-fixture-password")
    return {"signed_rounding_and_ancillary_wav_chunks": True, "wrong_password_rejected": True,
            "tampering_rejected": True, "truncation_rejected": True, "bounds_and_clipping_rejected": True,
            "overflow_preserves_original_wav_and_authentication": True}


def _windows(audio, location):
    start, end = padded_interval(audio, {"start": float(location["start_s"]), "end": float(location["end_s"])}, 0)
    first, last = interval_frames(audio, start, end)
    one_second = audio.rate // 4 * 4
    fixed_start = min(first, audio.frames - one_second)
    return (("short_alpha5", first, 128, 5), ("aligned_span_alpha5", first, (last - first) // 4 * 2, 5),
            ("one_second_alpha1", fixed_start, one_second // 2, 1),
            ("one_second_alpha5", fixed_start, one_second // 2, 5))


def evaluate(manifest, locations, output):
    regressions = _regressions()
    with locations.open(encoding="utf-8-sig", newline="") as stream:
        spans = {row["id"]: row for row in csv.DictReader(stream) if row["status"] == "located"}
    rows = []
    for _, case, wav in samples(manifest):
        audio = decode_wav(wav)
        for label, first, count, decay in _windows(audio, spans[case["id"]]):
            row = {"id": case["id"], "case": label, "start_sample": first, "coefficients": count,
                   "decay": decay, "duration_ms": 2000 * count / audio.rate, "payload_bytes": payload_size(count, decay),
                   "available_bytes": None, "status": "exact", "original_sha256": case["sha256"],
                   "recovered_sha256": None, "carrier_size_bytes": None, "extra_bytes": None,
                   "raw_original_segment_bytes": count * 4}
            try:
                carrier, volume = seal_fixture(wav, first, count, decay, PASSWORD, MAX_CHANGE, allow_overflow=True)
            except ValueError as exc:
                if str(exc) != "Fixed signal would clip a PCM sample":
                    raise
                row["status"] = "clipping_rejected"
            else:
                recovered = unseal_fixture(carrier, PASSWORD)
                assert recovered == wav
                overhead = len(carrier) - len(wav)
                row["status"] = "exact_riff_overflow" if overhead else "exact_same_size_pcm"
                row.update(available_bytes=volume, recovered_sha256=sha256(recovered).hexdigest(),
                           carrier_size_bytes=len(carrier), extra_bytes=overhead)
            rows.append(row)
    summary = {"samples": len(spans), "fixture": "fixed zero-sum pulses with no ASR input or model optimization",
               "carrier_pcm_change_limit_counts": MAX_CHANGE, "encryption": "AES-256-GCM",
               "regressions": regressions, "conditions": {}}
    for label in dict.fromkeys(row["case"] for row in rows):
        group = [row for row in rows if row["case"] == label]
        overflow = [row for row in group if row["status"] == "exact_riff_overflow"]
        summary["conditions"][label] = {"cases": len(group), "exact_same_size_wavs": sum(
            row["status"] == "exact_same_size_pcm" for row in group), "exact_with_riff_overflow": len(overflow),
            "median_extra_bytes_when_overflowed": float(np.median([row["extra_bytes"] for row in overflow]))
            if overflow else None,
            "aggregate_overflow_bytes_per_raw_segment_byte": sum(row["extra_bytes"] for row in overflow)
            / sum(row["raw_original_segment_bytes"] for row in overflow) if overflow else None, "clipping_rejected": sum(
            row["status"] == "clipping_rejected" for row in group)}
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
    parser.add_argument("--output", type=Path, default=EVALUATION / "signal_recovery")
    args = parser.parse_args()
    evaluate(args.manifest, args.locations, args.output)
