"""Evaluate the compact WAV carrier on fixed synthetic and real speech."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from audio_carrier import CHUNK_HEADER, CHUNK_ID, as_riff, create_carrier, recover_carrier, riff_chunks
from audio_privacy import Audio, decode_wav, encode_wav, protect, recover


BASE = Path(__file__).resolve().parent / "evaluation"
PASSWORD = "carrier-fixture-only-2026"


def fixtures():
    corpus = BASE / "corpus"
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    for case in manifest["cases"]:
        yield "synthetic", case["id"], corpus / case["file"], case["start"], case["end"], case["sha256"]
    natural = BASE / "natural"
    manifest = json.loads((natural / "manifest.json").read_text(encoding="utf-8"))
    cases = {case["id"]: case for case in manifest["cases"]}
    with (BASE / "natural_results" / "cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["margin_ms"] == "0" and row["status"] == "located":
                case = cases[row["id"]]
                yield "natural", case["id"], natural / case["file"], row["start"], row["end"], case["sha256"]


def reject(carrier, password=PASSWORD):
    try:
        recover_carrier(carrier, password)
    except ValueError:
        return True
    raise AssertionError("Unexpected recovery from invalid input")


def flip(data, index):
    return data[:index] + bytes([data[index] ^ 1]) + data[index + 1:]


def stereo_metadata_check():
    audio = Audio(8000, 2, 64, b"\x01\x02\x03\x04" * 64)
    plain = encode_wav(audio, audio.pcm)
    chunk = CHUNK_HEADER.pack(b"JUNK", 3) + b"tag\x00"
    original = as_riff(plain[8:12] + chunk + plain[12:] + chunk)
    public, _ = protect(original, "0.001", "0.003", PASSWORD)
    carrier = create_carrier(original, public, "0.001", "0.003", PASSWORD)
    assert recover_carrier(carrier, PASSWORD) == original
    assert all(kind != b"JUNK" for kind, *_ in riff_chunks(carrier))
    return True


def run(output, transcode):
    if transcode:
        from check_transcode import mp3_round_trip

    rows = []
    for group, case_id, path, start, end, checksum in fixtures():
        original = path.read_bytes()
        assert sha256(original).hexdigest() == checksum
        public, package = protect(original, start, end, PASSWORD)
        carrier = create_carrier(original, public, start, end, PASSWORD)
        assert decode_wav(carrier) == decode_wav(public)
        assert recover_carrier(carrier, PASSWORD) == original == recover(public, package, PASSWORD)
        chunks = {kind: (offset, position, end) for kind, offset, position, end, _ in riff_chunks(carrier)}
        audio_pos = chunks[b"data"][1]
        patch_offset, patch_pos, _ = chunks[CHUNK_ID]
        assert reject(flip(carrier, audio_pos)) and reject(flip(carrier, patch_pos + 30))
        assert reject(carrier, "wrong-password-fixture")
        assert reject(carrier[:-1]) and reject(as_riff(carrier[8:] + carrier[patch_offset:]))
        audio = decode_wav(carrier)
        rewritten = encode_wav(audio, audio.pcm)
        assert rewritten == public and reject(rewritten)
        mp3_rejected = None
        if transcode:
            transcoded = mp3_round_trip(carrier)
            assert all(kind != CHUNK_ID for kind, *_ in riff_chunks(transcoded))
            mp3_rejected = reject(transcoded)
        rows.append({"cohort": group, "id": case_id, "original_bytes": len(original),
                     "public_bytes": len(public), "separate_total_bytes": len(public) + len(package),
                     "carrier_bytes": len(carrier), "same_playback_pcm": True,
                     "exact_recovery": True, "wrong_password_rejected": True, "tampering_rejected": True,
                     "truncated_or_duplicate_chunk_rejected": True, "pcm_rewrap_rejected": True,
                     "mp3_roundtrip_rejected": mp3_rejected})
    summary = {"cases": len(rows), "stereo_with_metadata_exact": stereo_metadata_check(), "cohorts": {}}
    for group in ("synthetic", "natural"):
        subset = [row for row in rows if row["cohort"] == group]
        standalone = sum(row["separate_total_bytes"] for row in subset)
        carrier_total = sum(row["carrier_bytes"] for row in subset)
        summary["cohorts"][group] = {"cases": len(subset), "exact_recoveries": sum(row["exact_recovery"] for row in subset),
                                     "separate_bytes": standalone, "carrier_bytes": carrier_total,
                                     "byte_savings_rate": (standalone - carrier_total) / standalone,
                                     "mp3_rejections": sum(row["mp3_roundtrip_rejected"] for row in subset) if transcode else None}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mp3", action="store_true", help="Include MP3 round trips (requires PyAV)")
    parser.add_argument("--output", type=Path, default=BASE / "carrier_results")
    args = parser.parse_args()
    run(args.output, args.mp3)
