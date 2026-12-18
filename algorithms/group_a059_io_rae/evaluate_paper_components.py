"""Measure CPU coefficient packing, reversible PCM capacity, and spectral gain."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audio_carrier import CHUNK_HEADER, as_riff, unique_chunk
from audio_privacy import Audio, decode_wav, encode_wav
from perturbation_message import BLOCK_SIZE, COEFFICIENT_BITS, HEADER, decode_message, encode_message
from reversible_pcm import CapacityError, embed, extract


EVALUATION = Path(__file__).resolve().parent / "evaluation"
EPSILON, DECAY = 0.2, 5.0


def fixtures():
    for cohort, subdirectory in (("synthetic", "corpus"), ("librispeech", "natural")):
        directory = EVALUATION / subdirectory
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for case in manifest["cases"]:
            wav = (directory / case["file"]).read_bytes()
            if sha256(wav).hexdigest() != case["sha256"]:
                raise ValueError(f"WAV hash mismatch for {case['id']}")
            yield cohort, case, wav


def fixture_message(count, start=0):
    coefficients = np.arange(count, dtype=np.int32) % 31 - 15
    units = np.repeat(coefficients, BLOCK_SIZE)
    packet = encode_message(units, start, EPSILON, DECAY)
    decoded, decoded_start, epsilon, decay = decode_message(packet)
    np.testing.assert_array_equal(decoded, units)
    assert (decoded_start, epsilon, decay) == (start, EPSILON, DECAY)
    return packet


def _reject(function, *args):
    try:
        function(*args)
    except ValueError:
        return True
    raise AssertionError(f"{function.__name__} accepted invalid input")


def _regressions():
    original_pcm = np.tile(np.array([123, -456, 123, -456], dtype="<i2"), 1001)
    original_pcm[-3:] = (-32768, 32767, -32768)
    audio = Audio(16000, 2, original_pcm.size // 2, original_pcm.tobytes())
    plain = encode_wav(audio, audio.pcm)
    metadata = CHUNK_HEADER.pack(b"JUNK", 3) + b"tag\x00"
    original = as_riff(plain[8:12] + metadata + plain[12:] + metadata)
    packet = fixture_message(33, start=137)
    carrier, capacity = embed(original, packet)
    assert extract(carrier) == (original, packet)
    assert len(carrier) == len(original)
    assert extract(embed(original, bytes(capacity))[0]) == (original, bytes(capacity))
    assert _reject(embed, original, bytes(capacity + 1))
    _, _, audio_start, audio_end, _ = unique_chunk(carrier, b"data")
    damaged = bytearray(carrier)
    damaged[audio_end - 1] ^= 2
    assert _reject(extract, bytes(damaged)) and _reject(extract, carrier[:-1])
    assert _reject(extract, original) and audio_start > 44
    assert _reject(encode_message, [1, 2], 0, EPSILON, DECAY)
    assert _reject(encode_message, [16, 16], 0, EPSILON, DECAY)
    assert _reject(decode_message, packet[:-1])
    assert _reject(decode_message, packet[:-1] + bytes([packet[-1] | 1]))
    return {"stereo_metadata_and_peak_int16": True, "capacity_boundary": True,
            "corrupt_or_truncated_rejected": True, "invalid_coefficients_rejected": True}


def evaluate_carrier(cohort, case, wav):
    audio = decode_wav(wav)
    # Equal-duration continuous spans for all fixtures, with paper block size s=2.
    one_second_count = audio.rate // BLOCK_SIZE
    lengths = {"32_coefficients": 32, "256_coefficients": 256, "one_second": one_second_count}
    row = {"cohort": cohort, "id": case["id"], "audio_sha256": case["sha256"], "rate_hz": audio.rate}
    pcm = np.frombuffer(audio.pcm, dtype="<i2").astype(np.int32)
    for name, count in lengths.items():
        packet = fixture_message(count)
        row[f"{name}_bytes"] = len(packet)
        try:
            carrier, capacity = embed(wav, packet)
        except CapacityError as error:
            capacity = error.capacity_bytes
            row[f"{name}_exact"] = False
            continue
        exact = extract(carrier) == (wav, packet)
        assert exact and len(carrier) == len(wav)
        row[f"{name}_exact"] = exact
        carrier_pcm = np.frombuffer(decode_wav(carrier).pcm, dtype="<i2").astype(np.int32)
        difference = carrier_pcm - pcm
        assert np.max(np.abs(difference)) <= 1
        if name == "32_coefficients":
            row["max_abs_pcm_counts"] = int(np.max(np.abs(difference)))
            row["modified_samples"] = int(np.count_nonzero(difference))
            row["embedding_snr_db"] = float(10 * np.log10(np.dot(pcm.astype(float), pcm)
                                                           / np.dot(difference, difference)))
            repacked = encode_wav(audio, decode_wav(carrier).pcm)
            recovered_repacked, recovered_message = extract(repacked)
            assert decode_wav(recovered_repacked) == audio and recovered_message == packet
            row["pcm_rewrap_payload_exact"] = True
    max_coefficients = max(0, (capacity - HEADER.size) * 8 // COEFFICIENT_BITS)
    row.update(capacity_bytes=capacity, max_coefficients=max_coefficients,
               max_contiguous_span_ms=1000 * BLOCK_SIZE * max_coefficients / audio.rate)
    return row


def cumulative_spectrum():
    # Equal-amplitude, integer-cycle tones measure the DSP identity in isolation.
    rate = 16000
    tones = (100, 1000, 4000)
    time = np.arange(rate) / rate
    signal = sum(np.cos(2 * np.pi * frequency * time) for frequency in tones)
    accumulated = np.cumsum(signal - signal.mean())
    original_spectrum = np.fft.rfft(signal)
    cumulative_spectrum = np.fft.rfft(accumulated)
    gains = []
    for frequency in tones:
        measured = abs(cumulative_spectrum[frequency] / original_spectrum[frequency])
        predicted = 1 / (2 * abs(np.sin(np.pi * frequency / rate)))
        np.testing.assert_allclose(measured, predicted, rtol=1e-10)
        gains.append({"frequency_hz": frequency, "measured_gain_db": float(20 * np.log10(measured)),
                      "predicted_gain_db": float(20 * np.log10(predicted))})
    return gains


def run(output):
    regressions = _regressions()
    rows = [evaluate_carrier(cohort, case, wav) for cohort, case, wav in fixtures()]
    cohorts = {}
    for group in ("synthetic", "librispeech"):
        cases = [row for row in rows if row["cohort"] == group]
        capacities = [row["capacity_bytes"] for row in cases]
        snr = [row["embedding_snr_db"] for row in cases if "embedding_snr_db" in row]
        cohorts[group] = {"samples": len(cases),
                          "exact_32_coefficients": sum(row["32_coefficients_exact"] for row in cases),
                          "exact_256_coefficients": sum(row["256_coefficients_exact"] for row in cases),
                          "exact_one_second": sum(row["one_second_exact"] for row in cases),
                          "capacity_bytes_min_median_max": [min(capacities), float(np.median(capacities)),
                                                             max(capacities)],
                          "median_max_contiguous_span_ms": float(np.median(
                              [row["max_contiguous_span_ms"] for row in cases])),
                          "pcm_rewrap_exact": sum(row.get("pcm_rewrap_payload_exact", False) for row in cases),
                          "embedding_snr_db_min": min(snr, default=None)}
    summary = {"coefficient_range": [-15, 15], "block_size": BLOCK_SIZE, "bits_per_block": COEFFICIENT_BITS,
               "message_metadata_bytes": HEADER.size, "regressions": regressions, "cohorts": cohorts,
               "cumulative_spectrum_gains": cumulative_spectrum()}
    output.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EVALUATION / "paper_components")
    run(parser.parse_args().output)
