"""Compare phrase redaction margins on the fixed LibriSpeech subset."""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

from vosk import KaldiRecognizer, Model, SetLogLevel

from audio_privacy import decode_wav, protect, recover
from evaluate_asr import contains_joined_phrase, tokens, word_edits
from locate_phrase import load_locator, match_span, padded_interval, timed_words


ROOT = Path(__file__).resolve().parent
MARGINS = (0, 100, 200)
FIXTURE_PASSWORD = "course-natural-fixture-2026"


def transcribe(model, wav):
    audio = decode_wav(wav)
    if audio.channels != 1 or audio.rate != 16000:
        raise ValueError("This benchmark expects 16 kHz mono PCM")
    recognizer = KaldiRecognizer(model, audio.rate)
    pieces = []
    for offset in range(0, len(audio.pcm), 8000):
        if recognizer.AcceptWaveform(audio.pcm[offset:offset + 8000]):
            pieces.append(json.loads(recognizer.Result())["text"])
    pieces.append(json.loads(recognizer.FinalResult())["text"])
    return " ".join(piece for piece in pieces if piece)


def evaluate(locator_directory, vosk_directory, output):
    base = ROOT / "evaluation" / "natural"
    cases = json.loads((base / "manifest.json").read_text(encoding="utf-8"))["cases"]
    locator = load_locator(locator_directory)
    SetLogLevel(-1)
    recognizer = Model(str(vosk_directory.resolve()))
    rows = []
    for case in cases:
        original = (base / case["file"]).read_bytes()
        if sha256(original).hexdigest() != case["sha256"]:
            raise ValueError(f"WAV hash mismatch for {case['id']}")
        audio = decode_wav(original)
        located_words = timed_words(locator, original)
        span = match_span(located_words, case["phrase"])
        clean = transcribe(recognizer, original)
        phrase = tokens(case["phrase"])
        full, public = tokens(case["reference"]), tokens(case["public_reference"])
        for margin in MARGINS:
            row = {"id": case["id"], "speaker": case["speaker"], "phrase": case["phrase"],
                   "margin_ms": margin, "status": span["status"], "original_reference": case["reference"],
                   "public_reference": case["public_reference"],
                   "whisper_original": " ".join(item[0] for item in located_words),
                   "vosk_original": clean, "phrase_hit_original": int(contains_joined_phrase(tokens(clean), phrase)),
                   "original_edits": word_edits(full, tokens(clean)), "original_ref_words": len(full),
                   "start": None, "end": None, "vosk_protected": None, "phrase_hit_protected": None,
                   "public_edits": None, "public_ref_words": len(public), "recovered_identical": None}
            if span["status"] == "located":
                start, end = padded_interval(audio, span, margin)
                protected, package = protect(original, start, end, FIXTURE_PASSWORD)
                restored = recover(protected, package, FIXTURE_PASSWORD)
                changed = transcribe(recognizer, protected)
                row.update(start=start, end=end, vosk_protected=changed,
                           phrase_hit_protected=int(contains_joined_phrase(tokens(changed), phrase)),
                           public_edits=word_edits(public, tokens(changed)), recovered_identical=restored == original)
            rows.append(row)
        print(f"{case['id']}: {span['status']}", flush=True)

    summary = {"samples": len(cases), "speakers": len({case["speaker"] for case in cases}),
               "locator": "Whisper tiny.en", "evaluation_asr": "vosk-model-small-en-us-0.15",
               "vosk_version": version("vosk"), "margins": {}}
    for margin in MARGINS:
        group = [row for row in rows if row["margin_ms"] == margin]
        valid = [row for row in group if row["status"] == "located"]
        eligible = [row for row in valid if row["phrase_hit_original"]]
        summary["margins"][str(margin)] = {
            "located": len(valid), "unlocated": len(group) - len(valid),
            "original_hits_all": sum(row["phrase_hit_original"] for row in group),
            "original_hits_with_location": len(eligible),
            "protected_hits_in_eligible": sum(row["phrase_hit_protected"] for row in eligible),
            "protected_hits_all_located": sum(row["phrase_hit_protected"] for row in valid),
            "public_edits": sum(row["public_edits"] for row in valid),
            "public_reference_words": sum(row["public_ref_words"] for row in valid),
            "byte_exact_recovery": sum(row["recovered_identical"] for row in valid),
        }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whisper-model", type=Path)
    parser.add_argument("--vosk-model", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation" / "natural_results")
    args = parser.parse_args()
    evaluate(args.whisper_model, args.vosk_model, args.output)
