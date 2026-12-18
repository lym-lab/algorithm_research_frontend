"""Paired LibriSpeech controls with visible, audible phrase substitutions."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

import numpy as np

from audio_privacy import decode_wav, interval_frames
from evaluate_asr import contains_phrase, tokens, word_edits
from evaluate_spoken_aliases import DATA, DEMO_PASSWORD, verify_audio
from reversible_attenuation import Interval, make_carrier, protect_intervals, recover_carrier
from spoken_alias import replace


CONDITIONS = ("clean", "adaptive", "mute", "initial", "spoken")
MODELS = ("whisper", "vosk", "wav2vec2")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def variants(item, original, spoken, initial):
    audio = decode_wav(original)
    first, last = interval_frames(audio, item["start"], item["end"])
    section = np.frombuffer(audio.pcm, dtype="<i2")[first:last].astype(np.int32)
    peak = float(np.abs(section).max()) / 32768
    alpha = min(30, 5 * max(1, ceil(peak / 0.1)))
    yield "clean", original, None
    for condition, divisor in (("adaptive", alpha), ("mute", 0)):
        public, package = protect_intervals(original, [Interval(first, last, divisor)], DEMO_PASSWORD)
        carrier, mode, capacity = make_carrier(public, package)
        restored = recover_carrier(carrier, DEMO_PASSWORD)
        if restored != original:
            raise ValueError("Recovery mismatch")
        yield condition, carrier, {"mode": mode, "capacity": capacity, "payload": len(package),
                                   "divisor": divisor, "first": first, "last": last}
    for condition, recording in (("initial", initial), ("spoken", spoken)):
        carrier, info = replace(original, recording, item["start"], item["end"], DEMO_PASSWORD)
        verify_audio(original, carrier, info)
        yield condition, carrier, info


def score(item, transcript, condition):
    hypothesis = tokens(transcript)
    phrase = item["initial_alias"] if condition == "initial" else item["alias"]
    keyword, alias = tokens(item["keyword"]), tokens(phrase)
    reference = tokens(item["context"].replace("[MASK]", phrase))
    public = tokens(item["context"].replace("[MASK]", ""))
    private = set(keyword).difference(public)
    return {"keyword_hit": contains_phrase(hypothesis, keyword), "alias_hit": contains_phrase(hypothesis, alias),
            "unique_token_eligible": bool(private), "unique_token_hit": bool(private.intersection(hypothesis)),
            "alias_edits": word_edits(reference, hypothesis), "alias_words": len(reference),
            "public_edits": word_edits(public, hypothesis), "public_words": len(public)}


def summarize(plan, withheld, rows, files):
    summary = {"scope": "LibriSpeech, reference text, MFA, text-only Qwen, audible TTS replacement",
               "attempted": len(plan) + len(withheld), "processed": len(plan), "withheld": len(withheld),
               "speakers": len({item["speaker"] for item in plan}),
               "first_rank": sum(item["rank"] == 1 for item in plan),
               "three_candidates": sum(len(item["generation"]["accepted_candidates"]) == 3 for item in plan),
               "alpha_counts": dict(Counter(str(r["divisor"]) for r in files if r["condition"] == "adaptive")),
               "storage": {}, "results": {}}
    for condition in CONDITIONS[1:]:
        selected = [row for row in files if row["condition"] == condition]
        summary["storage"][condition] = dict(Counter(row["mode"] for row in selected))
    for cohort in ("heldout", "heldout_other", "combined"):
        for model in MODELS:
            subset = [row for row in rows if row["model"] == model and (cohort == "combined" or row["cohort"] == cohort)]
            baseline = {row["id"] for row in subset if row["condition"] == "clean" and row["keyword_hit"]}
            for condition in CONDITIONS:
                group = [row for row in subset if row["condition"] == condition]
                totals = {field: sum(r[field] for r in group) for field in
                          ("keyword_hit", "alias_hit", "unique_token_eligible", "unique_token_hit",
                           "alias_edits", "alias_words", "public_edits", "public_words")}
                totals.update(samples=len(group), clean_recognized=len(baseline),
                              retained_on_clean=sum(r["keyword_hit"] and r["id"] in baseline for r in group))
                summary["results"][f"{cohort}/{model}/{condition}"] = totals
    return summary


def evaluate(args):
    from automatic_privacy import models
    from evaluate_attenuation import transcribe_whisper
    from evaluate_author_samples import wav2vec
    from evaluate_natural import transcribe

    plan = read(args.inputs / "plan.json")
    withheld = read(args.inputs / "withheld.json")
    whisper, vosk = models(args.whisper, args.vosk)
    engines = {"whisper": lambda wav: transcribe_whisper(whisper, wav),
               "vosk": lambda wav: transcribe(vosk, wav),
               "wav2vec2": wav2vec(args.wav2vec, DATA / "author_samples/vocab.json")}
    args.output.mkdir(parents=True, exist_ok=False)
    rows, files = [], []
    for item in plan:
        name = item["id"] + ".wav"
        original = (DATA / item["cohort"] / name).read_bytes()
        spoken = (args.inputs / name).read_bytes()
        if sha256(original).hexdigest() != item["sha256"]:
            raise ValueError("Unexpected source")
        initial = (DATA / "real_aliases" / name).read_bytes()
        for condition, playback, info in variants(item, original, spoken, initial):
            key = {"id": item["id"], "cohort": item["cohort"], "condition": condition}
            if info is not None:
                files.append({**key, **info, "restored_sha256": sha256(original).hexdigest(),
                              "carrier_sha256": sha256(playback).hexdigest(), "bytes": len(playback)})
                if condition == "spoken":
                    (args.output / name).write_bytes(playback)
            for model, engine in engines.items():
                transcript = engine(playback)
                rows.append({**key, "model": model, "transcript": transcript, **score(item, transcript, condition)})
        print(item["id"], len(rows), flush=True)
    summary = summarize(plan, withheld, rows, files)
    with (args.output / "recognition.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for name, obj in (("files", files), ("summary", summary)):
        (args.output / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("whisper", "vosk", "wav2vec", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--inputs", type=Path, default=DATA / "real_ranked")
    evaluate(parser.parse_args())
