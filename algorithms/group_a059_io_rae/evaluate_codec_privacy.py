"""Measure whether complete phrase matches return after MP3 re-encoding."""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path

from vosk import Model, SetLogLevel

from audio_carrier import CHUNK_ID, create_carrier, recover_carrier, riff_chunks
from audio_privacy import protect
from check_transcode import mp3_round_trip
from evaluate_asr import contains_joined_phrase, tokens, word_edits
from evaluate_natural import transcribe as vosk_transcribe
from locate_phrase import load_locator
from verify_carrier import fixtures


ROOT = Path(__file__).resolve().parent
PASSWORD = "codec-fixture-only-2026"


def references():
    records = {}
    for name, group in (("corpus", "synthetic"), ("natural", "natural")):
        location = ROOT / "evaluation" / name / "manifest.json"
        data = json.loads(location.read_text(encoding="utf-8"))
        records.update({(group, row["id"]): row for row in data["cases"]})
    return records


def whisper_transcribe(model, audio):
    segments, _ = model.transcribe(BytesIO(audio), language="en", beam_size=5, temperature=0.0,
                                   condition_on_previous_text=False, vad_filter=False)
    return " ".join(segment.text.strip() for segment in segments).strip()


def run(whisper_path, vosk_path, output):
    whisper = load_locator(whisper_path)
    SetLogLevel(-1)
    vosk = Model(str(vosk_path.resolve()))
    record = references()
    rows = []
    for group, case_id, path, start, end, expected_hash in fixtures():
        original = path.read_bytes()
        assert sha256(original).hexdigest() == expected_hash
        public, _ = protect(original, start, end, PASSWORD)
        carrier = create_carrier(original, public, start, end, PASSWORD)
        reencoded_carrier = mp3_round_trip(carrier)
        reencoded_public = mp3_round_trip(public)
        assert reencoded_carrier == reencoded_public
        assert recover_carrier(carrier, PASSWORD) == original
        assert all(kind != CHUNK_ID for kind, *_ in riff_chunks(reencoded_carrier))
        try:
            recover_carrier(reencoded_carrier, PASSWORD)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Unexpected recovery after transcode for {case_id}")
        case = record[(group, case_id)]
        phrase, ref = tokens(case["phrase"]), tokens(case["public_reference"])
        row = {"cohort": group, "id": case_id, "phrase": case["phrase"],
               "public_reference": case["public_reference"], "public_words": len(ref)}
        for name, audio in (("clean", original), ("clean_mp3", mp3_round_trip(original)),
                            ("protected", public), ("protected_mp3", reencoded_public)):
            text = (whisper_transcribe(whisper, audio) if group == "synthetic" else vosk_transcribe(vosk, audio))
            row[name + "_transcript"] = text
            row[name + "_hit"] = int(contains_joined_phrase(tokens(text), phrase))
            if name.startswith("protected"):
                row[name + "_public_edits"] = word_edits(ref, tokens(text))
        row["carrier_auth_before"] = True
        row["carrier_auth_after"] = False
        rows.append(row)
        print(f"{group}: {case_id}", flush=True)

    summary = {"encoding": "libmp3lame, target 64 kb/s, PCM WAV -> MP3 -> PCM WAV", "pyav": version("av"),
               "recognizers": {"synthetic": "Whisper tiny.en", "natural": "Vosk small-en-us-0.15"}, "cohorts": {}}
    for group in ("synthetic", "natural"):
        subset = [row for row in rows if row["cohort"] == group]
        paired = [row for row in subset if row["clean_hit"] and row["clean_mp3_hit"]]
        summary["cohorts"][group] = {
            "samples": len(subset), "clean_hits": sum(row["clean_hit"] for row in subset),
            "clean_mp3_hits": sum(row["clean_mp3_hit"] for row in subset), "eligible_paired": len(paired),
            "protected_paired_hits": sum(row["protected_hit"] for row in paired),
            "protected_mp3_paired_hits": sum(row["protected_mp3_hit"] for row in paired),
            "protected_all_hits": sum(row["protected_hit"] for row in subset),
            "protected_mp3_all_hits": sum(row["protected_mp3_hit"] for row in subset),
            "protected_public_edits": sum(row["protected_public_edits"] for row in subset),
            "protected_mp3_public_edits": sum(row["protected_mp3_public_edits"] for row in subset),
            "public_reference_words": sum(row["public_words"] for row in subset),
            "carrier_recovered_before": sum(row["carrier_auth_before"] for row in subset),
            "carrier_recovered_after": sum(row["carrier_auth_after"] for row in subset),
        }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--whisper-model", type=Path)
    cli.add_argument("--vosk-model", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=ROOT / "evaluation" / "codec_results")
    args = cli.parse_args()
    run(args.whisper_model, args.vosk_model, args.output)
