"""Test audio-only timestamping with a user-designated phrase and closed failure."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median

import numpy as np
from vosk import KaldiRecognizer, Model, SetLogLevel

from audio_privacy import decode_wav, protect, recover
from evaluate_asr import MODEL_REVISION, contains_joined_phrase, tokens
from evaluate_attenuation import transcribe_whisper
from evaluate_heldout import _score, samples
from evaluate_mfa import _overlap
from evaluate_natural import FIXTURE_PASSWORD, transcribe
from evaluate_paper_components import EVALUATION
from locate_phrase import load_locator, match_span, padded_interval


def locate_from_pcm(model, wav, phrase):
    audio = decode_wav(wav)
    if audio.rate != 16000 or audio.channels != 1:
        raise ValueError("This benchmark expects 16 kHz mono PCM")
    pcm = np.frombuffer(audio.pcm, dtype="<i2").astype(np.float32) / 32768
    segments, _ = model.transcribe(pcm, language="en", beam_size=5, temperature=0.0,
                                   condition_on_previous_text=False, vad_filter=False, word_timestamps=True)
    words = [(word, item.start, item.end) for segment in segments for item in (segment.words or [])
             for word in tokens(item.word)]
    return match_span(words, phrase)


def _fallback_location(model, wav, phrase):
    audio = decode_wav(wav)
    recognizer = KaldiRecognizer(model, audio.rate)
    recognizer.SetWords(True)
    segments = []
    for offset in range(0, len(audio.pcm), 8000):
        if recognizer.AcceptWaveform(audio.pcm[offset:offset + 8000]):
            segments.extend(json.loads(recognizer.Result()).get("result", []))
    segments.extend(json.loads(recognizer.FinalResult()).get("result", []))
    words = [(word, item["start"], item["end"]) for item in segments for word in tokens(item["word"])]
    return match_span(words, phrase)


def evaluate(manifest, mfa_results, whisper_model, vosk_model, output, fallback_vosk=False):
    with (mfa_results / "locations.csv").open(encoding="utf-8-sig", newline="") as stream:
        forced = {row["id"]: row for row in csv.DictReader(stream) if row["status"] == "located"}
    with (mfa_results / "cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        previous = list(csv.DictReader(stream))
    vosk_rows = {(row["id"], row["condition"]): row for row in previous if row["recognizer"] == "vosk"}
    model = load_locator(whisper_model)
    SetLogLevel(-1)
    verifier = Model(str(vosk_model.resolve()))
    rows = []
    for _, case, wav in samples(manifest):
        key = case["id"]
        span = locate_from_pcm(model, wav, case["phrase"])
        primary_status = span["status"]
        source = "whisper" if primary_status == "located" else None
        if fallback_vosk and primary_status == "missing":
            alternate = _fallback_location(verifier, wav, case["phrase"])
            if alternate["status"] == "located":
                span, source = alternate, "vosk"
        row = {"id": key, "speaker": case["speaker"], "target_phrase": case["phrase"], "status": span["status"],
               "primary_status": primary_status, "locator_source": source,
               "mfa_located": key in forced, "start_s": None, "end_s": None, "interval_iou": None,
               "original_vosk_phrase_hit": vosk_rows[key, "clean"]["full_phrase_hit"] == "True",
               "protected_vosk_phrase_hit": None, "protected_vosk_any_target_word": None,
               "protected_vosk_transcript": None, "public_edits": None, "public_words": None,
               "mfa_public_edits": None, "byte_exact_recovery": None, "fallback_whisper_phrase_hit": None}
        if span["status"] == "located":
            start, end = padded_interval(decode_wav(wav), span, 0)
            protected, package = protect(wav, start, end, FIXTURE_PASSWORD)
            assert recover(protected, package, FIXTURE_PASSWORD) == wav
            protected_text = transcribe(verifier, protected)
            score = _score(case, "located", "mute", "vosk", protected_text)
            row.update(start_s=start, end_s=end, protected_vosk_phrase_hit=score["full_phrase_hit"],
                       protected_vosk_any_target_word=score["any_target_word"], protected_vosk_transcript=protected_text,
                       public_edits=score["public_edits"], public_words=score["public_words"], byte_exact_recovery=True)
            if source == "vosk":
                row["fallback_whisper_phrase_hit"] = contains_joined_phrase(
                    tokens(transcribe_whisper(model, protected)), tokens(case["phrase"]))
            if key in forced:
                reference = forced[key]
                row.update(interval_iou=_overlap((float(start), float(end)),
                                                 (float(reference["start_s"]), float(reference["end_s"]))),
                           mfa_public_edits=int(vosk_rows[key, "mute"]["public_edits"]))
        rows.append(row)
        print(f"{key}: {span['status']}", flush=True)
    located = [r for r in rows if r["status"] == "located"]
    eligible = [r for r in located if r["original_vosk_phrase_hit"]]
    paired = [r for r in located if r["mfa_located"]]
    fallback_located = [r for r in located if r["locator_source"] == "vosk"]
    with manifest.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    summary = {"manifest_sha256": checksum, "locator": "Whisper tiny.en word timestamps",
               "whisper_revision": MODEL_REVISION, "verification_model": vosk_model.name,
               "input": "16 kHz mono PCM and the user-designated phrase; no reference transcript to locator",
               "samples": len(rows), "located_and_protected": len(located), "withheld_on_no_unique_match": len(rows) - len(located),
               "vosk_fallback_enabled": fallback_vosk, "added_locations_from_vosk": len(fallback_located),
               "fallback_cases_with_full_phrase_after_protection_in_whisper": sum(
                   r["fallback_whisper_phrase_hit"] for r in fallback_located),
               "target_full_match_on_vosk_clean_detected": {"clean_detected_and_located": len(eligible),
                  "protected_hits": sum(r["protected_vosk_phrase_hit"] for r in eligible)},
               "protected_any_target_word_on_located": sum(r["protected_vosk_any_target_word"] for r in located),
               "byte_exact_recoveries": sum(r["byte_exact_recovery"] for r in located),
               "paired_mfa": {"cases": len(paired), "median_iou": median(r["interval_iou"] for r in paired) if paired else None,
                              "public_words": sum(r["public_words"] for r in paired),
                              "automatic_location_public_edits": sum(r["public_edits"] for r in paired),
                              "mfa_location_public_edits": sum(r["mfa_public_edits"] for r in paired)}}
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
    parser.add_argument("--mfa-results", type=Path, default=EVALUATION / "heldout_results")
    parser.add_argument("--whisper-model", type=Path, required=True)
    parser.add_argument("--vosk-model", type=Path, required=True)
    parser.add_argument("--fallback-vosk", action="store_true")
    parser.add_argument("--output", type=Path, default=EVALUATION / "reference_free")
    args = parser.parse_args()
    evaluate(args.manifest, args.mfa_results, args.whisper_model, args.vosk_model, args.output, args.fallback_vosk)
