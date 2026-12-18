"""Evaluate MFA-aligned redaction on the frozen, speaker-disjoint test split."""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from vosk import Model, SetLogLevel

from audio_privacy import decode_wav, protect, recover
from audio_transport import opus_round_trip
from evaluate_asr import MODEL_REVISION, contains_joined_phrase, tokens, word_edits
from evaluate_attenuation import transcribe_whisper
from evaluate_mfa import _word_timestamps, attenuate_interval, prepare
from evaluate_natural import FIXTURE_PASSWORD, transcribe as transcribe_vosk
from evaluate_paper_components import EVALUATION
from locate_phrase import load_locator, match_span, padded_interval


RAW = ("clean", "alpha_30", "mute", "mute_pad_100ms")
OPUS = ("opus_clean", "opus_mute")


def samples(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels = [case["id"] for case in manifest["cases"]]
    speakers = {case["speaker"] for case in manifest["cases"]}
    if not labels or len(set(labels)) != len(labels) or speakers.intersection(manifest["excluded_calibration_speakers"]):
        raise ValueError("Held-out manifest must have unique cases and disjoint speakers")
    for case in manifest["cases"]:
        if case["file"] != case["id"] + ".wav" or Path(case["file"]).name != case["file"]:
            raise ValueError("Unexpected held-out fixture filename")
        wav = (manifest_path.parent / case["file"]).read_bytes()
        if sha256(wav).hexdigest() != case["sha256"]:
            raise ValueError(f"WAV hash mismatch for {case['id']}")
        yield "heldout", case, wav


def _masked_variants(wav, span):
    audio = decode_wav(wav)
    start, end = padded_interval(audio, span, 0)
    padded_start, padded_end = padded_interval(audio, span, 100)
    muted, package = protect(wav, start, end, FIXTURE_PASSWORD)
    padded, padded_package = protect(wav, padded_start, padded_end, FIXTURE_PASSWORD)
    assert recover(muted, package, FIXTURE_PASSWORD) == wav
    assert recover(padded, padded_package, FIXTURE_PASSWORD) == wav
    return {"alpha_30": attenuate_interval(audio, start, end, 30), "mute": muted, "mute_pad_100ms": padded,
            "opus_mute": opus_round_trip(muted)}


def _score(case, status, condition, recognizer, transcript):
    target = tokens(case["phrase"])
    public = tokens(case["public_reference"])
    hypothesis = tokens(transcript)
    full_hit = contains_joined_phrase(hypothesis, target)
    return {"id": case["id"], "speaker": case["speaker"], "phrase": case["phrase"], "mfa_status": status,
            "condition": condition, "recognizer": recognizer, "transcript": transcript,
            "full_phrase_hit": full_hit, "any_target_word": full_hit or bool(set(target).intersection(hypothesis)),
            "public_edits": word_edits(public, hypothesis), "public_words": len(public)}


def _cluster_wer_difference(rows):
    speakers = sorted({r["speaker"] for r in rows})
    if not speakers:
        return None
    difference, words = [], []
    for speaker in speakers:
        normal = [r for r in rows if r["speaker"] == speaker and r["condition"] == "mute"]
        padded = [r for r in rows if r["speaker"] == speaker and r["condition"] == "mute_pad_100ms"]
        assert [r["id"] for r in normal] == [r["id"] for r in padded]
        difference.append(sum(r["public_edits"] for r in padded) - sum(r["public_edits"] for r in normal))
        words.append(sum(r["public_words"] for r in normal))
    draws = np.random.default_rng(20261215).integers(0, len(speakers), size=(2000, len(speakers)))
    values = 100 * np.asarray(difference)[draws].sum(axis=1) / np.asarray(words)[draws].sum(axis=1)
    return {"difference_pp": 100 * sum(difference) / sum(words),
            "speaker_bootstrap_95pct_pp": np.quantile(values, [0.025, 0.975]).tolist()}


def _summarize(rows):
    summary = {}
    for recognizer in ("whisper", "vosk"):
        selected = [row for row in rows if row["recognizer"] == recognizer]
        aligned = [row for row in selected if row["mfa_status"] == "located"]
        results = {}
        for condition in RAW + OPUS:
            baseline = "opus_clean" if condition in OPUS else "clean"
            baseline_hits = {r["id"] for r in aligned if r["condition"] == baseline and r["full_phrase_hit"]}
            subset = [r for r in aligned if r["condition"] == condition]
            results[condition] = {"samples": len(subset), "clean_detected": len(baseline_hits),
                                  "full_phrase_hits_all": sum(r["full_phrase_hit"] for r in subset),
                                  "full_phrase_hits_on_clean_detected": sum(r["full_phrase_hit"] for r in subset
                                                                           if r["id"] in baseline_hits),
                                  "any_target_word_all": sum(r["any_target_word"] for r in subset),
                                  "public_word_edits": sum(r["public_edits"] for r in subset),
                                  "public_words": sum(r["public_words"] for r in subset)}
        clean_rows = [row for row in selected if row["condition"] == "clean"]
        summary[recognizer] = {"all_clean_utterances": len(clean_rows), "all_clean_full_hits": sum(
            row["full_phrase_hit"] for row in clean_rows), "mfa_located": results["mute"]["samples"],
            "conditions_on_located_subset": results,
            "padding_minus_plain_mute_public_wer": _cluster_wer_difference(aligned)}
    return summary


def evaluate(manifest, alignments, whisper_model, vosk_model, output):
    exports = {}
    for path in alignments.rglob("*.json"):
        if path.stem in exports:
            raise ValueError(f"Duplicate alignment export for {path.stem}")
        exports[path.stem] = path
    if not exports:
        raise ValueError("No held-out MFA exports found")

    whisper = load_locator(whisper_model)
    SetLogLevel(-1)
    vosk = Model(str(vosk_model.resolve()))
    rows, locator_rows = [], []
    for _, case, wav in samples(manifest):
        path = exports.get(case["id"])
        span = match_span(_word_timestamps(path, tokens), case["phrase"]) if path else {"status": "no_export"}
        status = span["status"]
        variants = {"clean": wav, "opus_clean": opus_round_trip(wav)}
        if status == "located":
            variants.update(_masked_variants(wav, span))
        locator_rows.append({"id": case["id"], "speaker": case["speaker"], "status": status,
                             "start_s": span.get("start"), "end_s": span.get("end"),
                             "mute_and_pad_recovery_exact": status == "located"})
        for condition, candidate in variants.items():
            rows.append(_score(case, status, condition, "whisper", transcribe_whisper(whisper, candidate)))
            rows.append(_score(case, status, condition, "vosk", transcribe_vosk(vosk, candidate)))
        print(f"{case['id']}: {status}", flush=True)

    summary = {"manifest_sha256": sha256(manifest.read_bytes()).hexdigest(), "samples": len(locator_rows),
               "speakers": len({r["speaker"] for r in locator_rows}), "reference_supplied_to_mfa": True,
               "byte_exact_mute_and_pad_recoveries": sum(r["mute_and_pad_recovery_exact"] for r in locator_rows),
               "whisper_revision": MODEL_REVISION, "faster_whisper": version("faster-whisper"),
               "vosk": version("vosk"), "vosk_model": vosk_model.name, "pyav": version("av"),
               "recognizers": _summarize(rows)}
    output.mkdir(parents=True, exist_ok=True)
    for filename, table in (("cases.csv", rows), ("locations.csv", locator_rows)):
        with (output / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=table[0].keys())
            writer.writeheader()
            writer.writerows(table)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=EVALUATION / "heldout" / "manifest.json")
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("prepare-mfa")
    make.add_argument("corpus", type=Path)
    score = commands.add_parser("evaluate")
    score.add_argument("alignments", type=Path)
    score.add_argument("--whisper-model", type=Path, required=True)
    score.add_argument("--vosk-model", type=Path, required=True)
    score.add_argument("--output", type=Path, default=EVALUATION / "heldout_results")
    args = parser.parse_args()
    if args.command == "prepare-mfa":
        prepare(args.corpus, samples(args.manifest))
    else:
        evaluate(args.manifest, args.alignments, args.whisper_model, args.vosk_model, args.output)
