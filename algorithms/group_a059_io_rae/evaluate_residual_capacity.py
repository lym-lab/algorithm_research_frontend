"""Compare reversible carrier capacity at fixed PCM distortion limits."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from audio_carrier import CHUNK_HEADER, as_riff
from audio_privacy import Audio, decode_wav, encode_wav
from evaluate_paper_components import EVALUATION, fixture_message, fixtures
from perturbation_message import BLOCK_SIZE, COEFFICIENT_BITS, HEADER
from reversible_pcm import CapacityError, embed_expanded, extract_expanded


LIMITS = (4, 16, 64, 128, 256)


def _stress_check():
    rng = np.random.default_rng(20261215)
    total = 0
    for channels in (1, 2):
        for limit in LIMITS:
            for i in range(6):
                pcm = rng.integers(-20000, 20000, size=(2049, channels), dtype=np.int16)
                reference = pcm[:2048:2].clip(-14000, 14000)
                pcm[:2048:2] = reference
                pcm[1:2048:2] = reference + rng.integers(-i - 2, i + 3, size=reference.shape,
                                                         dtype=np.int16)
                pcm[-1] = 32767 if i % 2 else -32768
                audio = Audio(16000, channels, len(pcm), pcm.astype("<i2").tobytes())
                wav = encode_wav(audio, audio.pcm)
                metadata = CHUNK_HEADER.pack(b"JUNK", 3) + b"tag\x00"
                original = as_riff(wav[8:12] + metadata + wav[12:] + metadata)
                _, capacity = embed_expanded(original, b"\x00", limit)
                message = rng.bytes(capacity)
                carrier, _ = embed_expanded(original, message, limit)
                restored, recovered_message = extract_expanded(carrier)
                assert restored == original and recovered_message == message
                assert _difference(audio, carrier).max() <= limit
                try:
                    embed_expanded(original, message + b"\0", limit)
                except CapacityError as error:
                    assert error.capacity_bytes == capacity
                else:
                    raise AssertionError("Carrier accepted more than its declared capacity")
                total += 1
    return total


def _difference(audio, carrier):
    first = np.frombuffer(audio.pcm, dtype="<i2").astype(np.int32)
    second = np.frombuffer(decode_wav(carrier).pcm, dtype="<i2")
    return np.abs(first - second)


def _measure(cohort, case, wav, limit):
    audio = decode_wav(wav)
    one_second_count = audio.rate // BLOCK_SIZE
    packet = fixture_message(one_second_count)
    exact_one_second = False
    try:
        carrier, capacity = embed_expanded(wav, packet, limit)
        exact_one_second = True
    except CapacityError as error:
        capacity = error.capacity_bytes
        carrier = None
    max_count = max(0, (capacity - HEADER.size) * 8 // COEFFICIENT_BITS)
    if carrier is None and max_count:
        packet = fixture_message(max_count)
        carrier, _ = embed_expanded(wav, packet, limit)

    row = {"cohort": cohort, "id": case["id"], "max_allowed_pcm_change": limit,
           "one_second_payload_bytes": HEADER.size + (one_second_count * COEFFICIENT_BITS + 7) // 8,
           "capacity_bytes": capacity, "max_contiguous_span_ms": 1000 * BLOCK_SIZE * max_count / audio.rate,
           "one_second_exact": exact_one_second, "tested_message_bytes": 0,
           "max_observed_pcm_change": None, "embedding_snr_db": None}
    if carrier is not None:
        assert len(carrier) == len(wav) and extract_expanded(carrier) == (wav, packet)
        difference = _difference(audio, carrier).astype(np.float64)
        pcm = np.frombuffer(audio.pcm, dtype="<i2").astype(np.float64)
        observed = int(difference.max())
        assert observed <= limit and observed > 0
        snr = float(10 * np.log10(np.dot(pcm, pcm) / np.dot(difference, difference)))
        row.update(tested_message_bytes=len(packet), max_observed_pcm_change=observed, embedding_snr_db=snr)
    return row


def run(output, heldout_manifest=None):
    stress_trials = _stress_check()
    if heldout_manifest is None:
        corpus = fixtures()
    else:
        from evaluate_heldout import samples as heldout_samples

        corpus = heldout_samples(heldout_manifest)
    rows = [_measure(group, case, wav, limit) for group, case, wav in corpus for limit in LIMITS]
    calibration = {}
    for group in dict.fromkeys(row["cohort"] for row in rows):
        calibration[group] = {}
        for limit in LIMITS:
            subset = [r for r in rows if r["cohort"] == group and r["max_allowed_pcm_change"] == limit]
            calibration[group][limit] = {"samples": len(subset),
                                         "byte_exact_carrier_trials": sum(bool(r["tested_message_bytes"]) for r in subset),
                                         "exact_one_second": sum(r["one_second_exact"] for r in subset),
                                         "median_capacity_bytes": median(r["capacity_bytes"] for r in subset),
                                         "median_span_ms": median(r["max_contiguous_span_ms"] for r in subset),
                                         "min_snr_db": min((r["embedding_snr_db"] for r in subset
                                                            if r["embedding_snr_db"] is not None), default=None)}
    summary = {"variant": "bounded multilevel prediction-error expansion with histogram shifting",
               "coefficient_bits": COEFFICIENT_BITS, "coefficient_block_size": BLOCK_SIZE,
               "stress_trials_byte_exact": stress_trials, "cohorts": calibration}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout-manifest", type=Path)
    parser.add_argument("--output", type=Path, default=EVALUATION / "residual_capacity")
    args = parser.parse_args()
    run(args.output, args.heldout_manifest)
