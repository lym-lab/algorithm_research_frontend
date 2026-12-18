"""Compare audible attenuation and redaction with fixed MFA intervals and two ASRs."""

import argparse
import csv
from importlib.metadata import version
import json
from math import ceil
from pathlib import Path

import numpy as np
from vosk import Model, SetLogLevel

from audio_privacy import decode_wav, interval_frames, protect, recover
from evaluate_asr import MODEL_REVISION, contains_joined_phrase, tokens, word_edits
from evaluate_mfa import attenuate_interval
from evaluate_natural import FIXTURE_PASSWORD, transcribe as transcribe_vosk
from evaluate_paper_components import EVALUATION, fixtures
from locate_phrase import load_locator


CONDITIONS = ("original", "alpha_5", "alpha_15", "alpha_30", "peak_adaptive", "mute")


def transcribe_whisper(model, wav):
    audio = decode_wav(wav)
    if audio.rate != 16000 or audio.channels != 1:
        raise ValueError("This benchmark expects 16 kHz mono PCM")
    pcm = np.frombuffer(audio.pcm, dtype="<i2").astype(np.float32) / 32768
    segments, _ = model.transcribe(pcm, language="en", beam_size=5, temperature=0.0,
                                   condition_on_previous_text=False, vad_filter=False)
    return " ".join(segment.text.strip() for segment in segments).strip()


def _variants(wav, start, end):
    audio = decode_wav(wav)
    first, last = interval_frames(audio, start, end)
    begin, finish = first * audio.frame_size, last * audio.frame_size
    segment = np.frombuffer(audio.pcm[begin:finish], dtype="<i2").astype(np.int32)
    peak = int(np.max(np.abs(segment))) / 32768
    adaptive = min(30, 5 * max(1, ceil(peak / 0.1)))
    masked, package = protect(wav, start, end, FIXTURE_PASSWORD)
    assert recover(masked, package, FIXTURE_PASSWORD) == wav
    yield "original", 1, wav
    for condition, alpha in (("alpha_5", 5), ("alpha_15", 15), ("alpha_30", 30), ("peak_adaptive", adaptive)):
        attenuated = attenuate_interval(audio, start, end, alpha)
        pcm = decode_wav(attenuated).pcm
        assert pcm[:begin] == audio.pcm[:begin] and pcm[finish:] == audio.pcm[finish:]
        yield condition, alpha, attenuated
    yield "mute", None, masked


def evaluate(whisper_path, vosk_path, alignment_table, output):
    model = load_locator(whisper_path)
    SetLogLevel(-1)
    vosk = Model(str(vosk_path.resolve()))
    with alignment_table.open(encoding="utf-8-sig", newline="") as stream:
        alignment = {row["id"]: row for row in csv.DictReader(stream) if row["status"] == "located"}
    rows = []
    for cohort, case, wav in fixtures():
        if cohort != "librispeech":
            continue
        match = alignment[case["id"]]
        start, end = match["mfa_start"], match["mfa_end"]
        target, public, full = tokens(case["phrase"]), tokens(case["public_reference"]), tokens(case["reference"])
        for condition, alpha, variant in _variants(wav, start, end):
            transcripts = {"whisper": transcribe_whisper(model, variant), "vosk": transcribe_vosk(vosk, variant)}
            for recognizer, transcript in transcripts.items():
                hypothesis = tokens(transcript)
                rows.append({"id": case["id"], "phrase": case["phrase"], "recognizer": recognizer,
                             "condition": condition, "alpha": alpha, "start_s": start, "end_s": end,
                             "transcript": transcript, "phrase_hit": contains_joined_phrase(hypothesis, target),
                             "public_edits": word_edits(public, hypothesis), "public_words": len(public),
                             "full_edits": word_edits(full, hypothesis), "full_words": len(full)})
        print(f"{case['id']} evaluated", flush=True)

    summary = {"corpus": "fixed 12-utterance LibriSpeech subset", "intervals": "MFA on reference transcripts",
               "whisper_revision": MODEL_REVISION, "whisper_version": version("faster-whisper"),
               "vosk_version": version("vosk"), "vosk_model": vosk_path.name,
               "peak_adaptive_rule": "min(30, 5 * max(1, ceil(normalized masked peak / 0.1)))",
               "recognizers": {}}
    for recognizer in ("whisper", "vosk"):
        original = [r for r in rows if r["recognizer"] == recognizer and r["condition"] == "original"]
        clean_hits = {r["id"] for r in original if r["phrase_hit"]}
        results = {}
        for condition in CONDITIONS:
            subset = [r for r in rows if r["recognizer"] == recognizer and r["condition"] == condition]
            results[condition] = {"phrase_hits_all": sum(r["phrase_hit"] for r in subset),
                                  "phrase_hits_on_clean_recognized": sum(r["phrase_hit"] for r in subset
                                                                         if r["id"] in clean_hits),
                                  "public_word_edits": sum(r["public_edits"] for r in subset),
                                  "public_reference_words": sum(r["public_words"] for r in subset)}
        summary["recognizers"][recognizer] = {"samples": len(original), "clean_phrase_hits": len(clean_hits),
                                              "conditions": results}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whisper-model", type=Path, required=True)
    parser.add_argument("--vosk-model", type=Path, required=True)
    parser.add_argument("--alignments", type=Path, default=EVALUATION / "mfa_results" / "cases.csv")
    parser.add_argument("--output", type=Path, default=EVALUATION / "attenuation_results")
    args = parser.parse_args()
    evaluate(args.whisper_model, args.vosk_model, args.alignments, args.output)
