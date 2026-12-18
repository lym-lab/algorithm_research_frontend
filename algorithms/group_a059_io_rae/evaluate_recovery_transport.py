"""Test the exact recovery boundary of three carriers across local transports."""

import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path

from audio_carrier import CHUNK_HEADER, as_riff, create_carrier, recover_carrier
from audio_privacy import decode_wav, protect, recover
from audio_transport import TRANSPORTS, flac_round_trip
from evaluate_paper_components import EVALUATION, fixture_message, fixtures
from reversible_pcm import embed_expanded, extract_expanded


PASSWORD = "recovery-transport-fixture-only"


def _exact_or_rejected(recover_operation, expected, *inputs):
    try:
        result = recover_operation(*inputs)
    except ValueError:
        return False
    if result != expected:
        raise AssertionError("Recovery returned unverified data")
    return True


def _metadata_check(masked, packet):
    metadata = CHUNK_HEADER.pack(b"JUNK", 3) + b"tag\0"
    tagged = as_riff(masked[8:12] + metadata + masked[12:] + metadata)
    expanded, _ = embed_expanded(tagged, packet, 128)
    exact = _exact_or_rejected(extract_expanded, (tagged, packet), expanded)
    transported = flac_round_trip(expanded)
    same_pcm = decode_wav(transported) == decode_wav(expanded)
    rejected = not _exact_or_rejected(extract_expanded, (tagged, packet), transported)
    assert exact and same_pcm and rejected
    return {"untouched_tagged_wav_exact": exact, "flac_pcm_identical": same_pcm,
            "flac_with_removed_metadata_rejected": rejected}


def evaluate(output):
    with (EVALUATION / "mfa_results" / "cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        intervals = {row["id"]: (row["mfa_start"], row["mfa_end"])
                     for row in csv.DictReader(stream) if row["status"] == "located"}
    packet = fixture_message(32)
    rows = []
    metadata_check = None
    for _, case, original in fixtures():
        start, end = intervals[case["id"]]
        masked, package = protect(original, start, end, PASSWORD)
        if metadata_check is None:
            metadata_check = _metadata_check(masked, packet)
        riff = create_carrier(original, masked, start, end, PASSWORD)
        expanded, _ = embed_expanded(masked, packet, 128)
        for label, transform in TRANSPORTS.items():
            transported_masked = transform(masked)
            transported_riff = transform(riff)
            transported_expanded = transform(expanded)
            separate_ok = _exact_or_rejected(recover, original, transported_masked, package, PASSWORD)
            riff_ok = _exact_or_rejected(recover_carrier, original, transported_riff, PASSWORD)
            expanded_ok = _exact_or_rejected(extract_expanded, (masked, packet), transported_expanded)
            rows.append({"id": case["id"], "transport": label,
                         "masked_pcm_identical": decode_wav(transported_masked) == decode_wav(masked),
                         "masked_file_identical": transported_masked == masked,
                         "separate_package_original_exact": separate_ok,
                         "riff_carrier_original_exact": riff_ok,
                         "expanded_pcm_and_message_exact": expanded_ok})
    identity = [row for row in rows if row["transport"] == "original"]
    assert len(identity) == 20
    assert all(row["separate_package_original_exact"] and row["riff_carrier_original_exact"]
               and row["expanded_pcm_and_message_exact"] for row in identity)
    summary = {"pyav": version("av"), "pcm_carrier_payload_bytes": len(packet),
               "noncanonical_header_edge_case": metadata_check, "transports": {}}
    for label in TRANSPORTS:
        group = [row for row in rows if row["transport"] == label]
        summary["transports"][label] = {"samples": len(group), **{
            col: sum(row[col] for row in group) for col in group[0] if col not in {"id", "transport"}}}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EVALUATION / "transport_recovery")
    evaluate(parser.parse_args().output)
