"""Prepare a fixed corpus and evaluate MFA word intervals exported as JSON."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from audio_privacy import decode_wav, encode_wav, interval_frames, protect, recover
from evaluate_paper_components import EVALUATION, fixtures


def prepare(corpus, samples=None):
    for cohort, case, wav in fixtures() if samples is None else samples:
        speaker = str(case.get("speaker", "zira"))
        directory = corpus / cohort / speaker
        directory.mkdir(parents=True, exist_ok=True)
        (directory / (case["id"] + ".wav")).write_bytes(wav)
        (directory / (case["id"] + ".lab")).write_text(case["reference"] + "\n", encoding="utf-8")


def _word_timestamps(path, tokenize):
    tiers = json.loads(path.read_text(encoding="utf-8-sig"))["tiers"]
    word_tiers = [tier for name, tier in tiers.items() if name == "words" or name.endswith(" - words")]
    if len(word_tiers) != 1:
        raise ValueError(f"Expected one MFA word tier for {path.name}")
    return [(token, start, end) for start, end, label in word_tiers[0]["entries"]
            for token in tokenize(label)]


def attenuate_interval(audio, start, end, divisor):
    if divisor < 1:
        raise ValueError("Attenuation divisor must be at least one")
    first, last = interval_frames(audio, start, end)
    pcm = np.frombuffer(audio.pcm, dtype="<i2").copy().reshape(-1, audio.channels)
    pcm[first:last] = np.rint(pcm[first:last] / divisor)
    return encode_wav(audio, pcm.tobytes())


def _overlap(span, reference):
    start, end = span
    ref_start, ref_end = reference
    intersection = max(0.0, min(end, ref_end) - max(start, ref_start))
    union = max(end, ref_end) - min(start, ref_start)
    return intersection / union


def evaluate(alignments, vosk_model, output, acoustic, dictionary, mfa_version):
    from hashlib import file_digest

    from vosk import Model, SetLogLevel

    from evaluate_asr import contains_joined_phrase, tokens, word_edits
    from evaluate_natural import FIXTURE_PASSWORD, transcribe
    from locate_phrase import match_span, padded_interval

    exports = {}
    for path in alignments.rglob("*.json"):
        if path.stem in exports:
            raise ValueError(f"Duplicate alignment export for {path.stem}")
        exports[path.stem] = path
    if not exports:
        raise ValueError("No MFA JSON alignments found")

    with (EVALUATION / "natural_results" / "cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        whisper = {row["id"]: row for row in csv.DictReader(stream) if row["margin_ms"] == "0"}
    SetLogLevel(-1)
    recognizer = Model(str(vosk_model.resolve()))
    rows = []
    for cohort, case, wav in fixtures():
        case_id = case["id"]
        audio = decode_wav(wav)
        path = exports.get(case_id)
        words = _word_timestamps(path, tokens) if path else []
        span = match_span(words, case["phrase"]) if path else {"status": "no_export"}
        row = {"cohort": cohort, "id": case_id, "phrase": case["phrase"], "status": span["status"],
               "mfa_word_count": len(words), "mfa_start": None, "mfa_end": None,
               "reference_start": None, "reference_end": None, "interval_iou": None}
        if cohort == "synthetic":
            row.update(reference_source="synthetic splice", reference_start=case["start"],
                       reference_end=case["end"])
        else:
            row.update(reference_source="Whisper tiny.en", reference_start=whisper[case_id]["start"] or None,
                       reference_end=whisper[case_id]["end"] or None)
        if span["status"] == "located":
            if not 0 <= span["start"] < span["end"] <= audio.frames / audio.rate + 0.02:
                raise ValueError(f"MFA returned an invalid interval for {case_id}")
            start, end = padded_interval(audio, span, 0)
            row.update(mfa_start=start, mfa_end=end)
            if row["reference_start"] is not None:
                row["interval_iou"] = _overlap((float(start), float(end)),
                                               (float(row["reference_start"]), float(row["reference_end"])))
            if cohort == "librispeech":
                target = tokens(case["phrase"])
                public = tokens(case["public_reference"])
                masked, package = protect(wav, start, end, FIXTURE_PASSWORD)
                row["mfa_muted_byte_exact_recovery"] = recover(masked, package, FIXTURE_PASSWORD) == wav
                assert row["mfa_muted_byte_exact_recovery"]
                conditions = {"original": wav, "mfa_muted": masked,
                              "mfa_attenuated": attenuate_interval(audio, start, end, 5)}
                if row["reference_start"] is not None:
                    conditions["whisper_muted"], _ = protect(
                        wav, row["reference_start"], row["reference_end"], FIXTURE_PASSWORD)
                row["public_reference_words"] = len(public)
                for name, condition in conditions.items():
                    transcript = transcribe(recognizer, condition)
                    words = tokens(transcript)
                    row[f"{name}_transcript"] = transcript
                    row[f"{name}_phrase_hit"] = contains_joined_phrase(words, target)
                    row[f"{name}_public_edits"] = word_edits(public, words)
        rows.append(row)

    summary = {"mfa_version": mfa_version, "alignment_input": "reference transcripts", "cohorts": {},
               "vosk_model": vosk_model.name, "attenuation_divisor": 5}
    for label, path in (("acoustic", acoustic), ("dictionary", dictionary)):
        with path.open("rb") as stream:
            summary[label] = {"filename": path.name, "sha256": file_digest(stream, "sha256").hexdigest()}
    for cohort in ("synthetic", "librispeech"):
        subset = [row for row in rows if row["cohort"] == cohort]
        ious = [row["interval_iou"] for row in subset if row["interval_iou"] is not None]
        summary["cohorts"][cohort] = {"samples": len(subset),
                                       "located": sum(row["status"] == "located" for row in subset),
                                       "paired_intervals": len(ious),
                                       "median_interval_iou": median(ious) if ious else None}
    paired = [row for row in rows if "whisper_muted_phrase_hit" in row]
    results = {}
    for name in ("original", "whisper_muted", "mfa_muted", "mfa_attenuated"):
        results[name] = {"phrase_hits_on_clean_recognized": sum(
            row[f"{name}_phrase_hit"] for row in paired if row["original_phrase_hit"]),
            "public_word_edits": sum(row[f"{name}_public_edits"] for row in paired)}
    summary["paired_librispeech_asr"] = {"cases": len(paired),
                                        "clean_recognized": sum(row["original_phrase_hit"] for row in paired),
                                        "public_reference_words": sum(row["public_reference_words"] for row in paired),
                                        "conditions": results}
    summary["librispeech_mfa_muted_byte_exact_recoveries"] = sum(
        row.get("mfa_muted_byte_exact_recovery", False) for row in rows)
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
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("prepare")
    make.add_argument("corpus", type=Path)
    score = commands.add_parser("evaluate")
    score.add_argument("alignments", type=Path)
    score.add_argument("--vosk-model", type=Path, required=True)
    score.add_argument("--acoustic", type=Path, required=True)
    score.add_argument("--dictionary", type=Path, required=True)
    score.add_argument("--mfa-version", required=True)
    score.add_argument("--output", type=Path, default=EVALUATION / "mfa_results")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.corpus)
    else:
        evaluate(args.alignments, args.vosk_model, args.output, args.acoustic, args.dictionary, args.mfa_version)
