"""Benchmark reversible multi-interval attenuation on fixed MFA-aligned speech."""

import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median

import numpy as np

from audio_carrier import CHUNK_HEADER, as_riff
from audio_privacy import Audio, decode_wav, encode_wav, interval_frames
from evaluate_asr import MODEL_REVISION, contains_joined_phrase, tokens, word_edits
from reversible_attenuation import (
    Interval,
    _pack_residue,
    _restore_residue,
    make_carrier,
    protect_intervals,
    recover_carrier,
    recover_intervals,
)


EVALUATION = Path(__file__).resolve().parent / "evaluation"
COHORTS = ("heldout", "heldout_other")
CONDITIONS = {"original": None, "alpha_5": 5, "alpha_30": 30, "mute": 0}
PASSWORD = "multi-interval-public-fixture"


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _starts(words, phrase):
    return [i for i in range(len(words) - len(phrase) + 1) if words[i:i + len(phrase)] == phrase]


def prepare(alignment_roots, destination):
    from evaluate_mfa import _word_timestamps

    cases = []
    for cohort, alignment in zip(COHORTS, alignment_roots, strict=True):
        directory = EVALUATION / cohort
        exports = {path.stem: path for path in alignment.rglob("*.json")}
        for case in _json(directory / "manifest.json")["cases"]:
            case_id = case["id"]
            audio = decode_wav((directory / case["file"]).read_bytes())
            path = exports[case_id]
            words = _word_timestamps(path, tokens)
            text = [word[0] for word in words]
            reference = tokens(case["reference"])
            if text != reference:
                raise ValueError(f"MFA word tier does not match the reference for {case_id}")
            primary = tokens(case["phrase"])
            first, = _starts(text, primary)
            last = first + len(primary)
            # Choose a distant, unique two-word phrase with a gap of at least one public word.
            options = [i for i in range(len(text) - 1)
                       if (i + 2 < first or i > last) and len(_starts(text, text[i:i + 2])) == 1
                       and any(len(word) >= 4 for word in text[i:i + 2]) and set(primary).isdisjoint(text[i:i + 2])]
            extra = max(options, key=lambda i: (abs(i - first), -i), default=None)
            raw_ranges = [(first, last)]
            if extra is not None:
                raw_ranges.append((extra, extra + 2))
            spans = []
            kept = text.copy()
            for begin, end in sorted(raw_ranges, reverse=True):
                seconds = (f"{max(0, words[begin][1]):.6f}", f"{min(audio.frames / audio.rate, words[end - 1][2]):.6f}")
                sample_range = interval_frames(audio, *seconds)
                spans.append({"phrase": " ".join(text[begin:end]), "first": sample_range[0], "last": sample_range[1]})
                del kept[begin:end]
            cases.append({"cohort": cohort, "id": case_id, "source_sha256": case["sha256"],
                          "alignment_sha256": sha256(path.read_bytes()).hexdigest(),
                          "spans": list(reversed(spans)), "public_reference": " ".join(kept)})
    manifest = {"alignment": "MFA on reference transcripts", "secondary_selection": "Distant unique bigram with a public word gap, chosen before ASR",
                "cases": cases}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _reject(operation, *args):
    try:
        operation(*args)
    except ValueError:
        return True
    raise AssertionError(f"{operation.__name__} accepted an invalid input")


def regressions():
    all_samples = np.arange(-32768, 32768, dtype=np.int32).astype("<i2")
    for divisor in (0, *range(2, 31)):
        test = all_samples.copy()
        residual = _pack_residue(test, divisor)
        _restore_residue(test, residual, divisor)
        assert np.array_equal(test, all_samples)
    audio = Audio(16000, 2, 1024, all_samples[2000:4048].tobytes())
    canonical = encode_wav(audio, audio.pcm)
    info = CHUNK_HEADER.pack(b"JUNK", 3) + b"tag\0"
    stereo = as_riff(canonical[8:12] + info + canonical[12:] + info)
    spans = [Interval(512, 1024, 30), Interval(0, 5, 0), Interval(5, 9, 5)]
    public, package = protect_intervals(stereo, spans, PASSWORD)
    assert b"JUNK" not in public[:44] and len(public) == len(canonical)
    assert recover_intervals(public, package, PASSWORD) == stereo
    carrier, _, _ = make_carrier(public, package)
    assert recover_carrier(carrier, PASSWORD) == stereo
    wrong = _reject(recover_carrier, carrier, "wrong-multi-interval-password")
    damaged = package[:-1] + bytes([package[-1] ^ 1])
    mismatched_public = public[:-1] + bytes([public[-1] ^ 1])
    assert _reject(recover_intervals, public, damaged, PASSWORD)
    assert _reject(recover_intervals, mismatched_public, package, PASSWORD)
    assert _reject(recover_carrier, carrier[:-1], PASSWORD)
    assert _reject(protect_intervals, stereo, [Interval(0, 12, 5), Interval(9, 20, 0)], PASSWORD)
    assert _reject(protect_intervals, stereo, [Interval(0, 1025, 5)], PASSWORD)
    return {"all_int16_values_per_divisor": len(all_samples), "divisors_and_mute": 30,
            "stereo_and_noncanonical_metadata": True, "adjacent_and_unsorted_intervals": True,
            "incorrect_password_rejected": wrong, "modified_audio_and_package_rejected": True,
            "truncated_carrier_rejected": True, "overlap_and_bounds_rejected": True}


def _audio_variants(case, original):
    audio = decode_wav(original)
    source = np.frombuffer(audio.pcm, dtype="<i2")
    covered = np.zeros(audio.frames, dtype=bool)
    assert audio.channels == 1
    for span in case["spans"]:
        covered[span["first"]:span["last"]] = True
    yield "original", original, None
    for condition, divisor in CONDITIONS.items():
        if divisor is None:
            continue
        intervals = [Interval(span["first"], span["last"], divisor) for span in case["spans"]]
        public, package = protect_intervals(original, intervals, PASSWORD)
        carrier, mode, capacity = make_carrier(public, package)
        separate = recover_intervals(public, package, PASSWORD)
        embedded = recover_carrier(carrier, PASSWORD)
        assert separate == embedded == original
        unembedded_pcm = np.frombuffer(decode_wav(public).pcm, dtype="<i2")
        expected = source[covered] // divisor if divisor else 0
        assert np.all(unembedded_pcm[covered] == expected) and np.array_equal(unembedded_pcm[~covered], source[~covered])
        playback = np.frombuffer(decode_wav(carrier).pcm, dtype="<i2")
        assert playback.size == source.size
        peak_addition = int(np.max(np.abs(playback.astype(np.int32) - unembedded_pcm)))
        assert peak_addition <= 128
        metadata = {"original_bytes": len(original), "public_bytes": len(public), "carrier_bytes": len(carrier),
                    "full_wav_package_bytes": len(original) + 48, "package_bytes": len(package), "carrier_mode": mode,
                    "pcm_capacity_bytes": capacity, "carrier_peak_added_counts": peak_addition,
                    "covered_samples": int(covered.sum()), "exact_recovery": True,
                    "original_sha256": case["source_sha256"], "recovered_sha256": sha256(embedded).hexdigest()}
        yield condition, carrier, metadata


def _score(case, recognizer, condition, transcript):
    phrases = [tokens(span["phrase"]) for span in case["spans"]]
    hypothesis, public = tokens(transcript), tokens(case["public_reference"])
    hits = [contains_joined_phrase(hypothesis, phrase) for phrase in phrases]
    return {"cohort": case["cohort"], "id": case["id"], "condition": condition, "recognizer": recognizer,
            "transcript": transcript, "targets": len(phrases), "phrase_hits": sum(hits),
            "phrase_hit_flags": json.dumps(hits), "public_edits": word_edits(public, hypothesis), "public_words": len(public)}


def summarize(recovery, recognition):
    results = {"recovery": {}, "recognizers": {}}
    for condition in CONDITIONS.keys() - {"original"}:
        selected = [row for row in recovery if row["condition"] == condition]
        results["recovery"][condition] = {"samples": len(selected),
            "byte_exact": sum(row["exact_recovery"] for row in selected),
            "same_size_pcm": sum(row["carrier_mode"] == "pcm" and row["carrier_bytes"] == row["public_bytes"] for row in selected),
            "riff_fallback": sum(row["carrier_mode"] == "riff" for row in selected),
            "median_package_bytes": median(row["package_bytes"] for row in selected),
            "sum_package_to_full_wav_ratio": sum(row["package_bytes"] for row in selected) / sum(row["full_wav_package_bytes"] for row in selected)}
    for model in dict.fromkeys(row["recognizer"] for row in recognition):
        model_rows = [row for row in recognition if row["recognizer"] == model]
        originals = {row["id"]: json.loads(row["phrase_hit_flags"]) for row in model_rows if row["condition"] == "original"}
        conditions = {}
        for condition in CONDITIONS:
            selected = [row for row in model_rows if row["condition"] == condition]
            on_baseline = sum(sum(old and new for old, new in zip(originals[row["id"]], json.loads(row["phrase_hit_flags"]), strict=True))
                              for row in selected)
            conditions[condition] = {"utterances": len(selected), "targets": sum(row["targets"] for row in selected),
                "phrase_hits": sum(row["phrase_hits"] for row in selected), "hits_on_clean_recognized_targets": on_baseline,
                "public_edits": sum(row["public_edits"] for row in selected), "public_words": sum(row["public_words"] for row in selected)}
        results["recognizers"][model] = conditions
    return results


def evaluate(manifest_path, output, whisper_path=None, vosk_path=None):
    checks = regressions()
    cases = _json(manifest_path)["cases"]
    recognizers = {}
    versions = {}
    if whisper_path:
        from evaluate_attenuation import transcribe_whisper
        from locate_phrase import load_locator

        whisper = load_locator(whisper_path)
        recognizers["whisper"] = lambda wav: transcribe_whisper(whisper, wav)
        versions["whisper"] = {"version": version("faster-whisper"), "revision": MODEL_REVISION}
    if vosk_path:
        from vosk import Model, SetLogLevel
        from evaluate_natural import transcribe

        SetLogLevel(-1)
        vosk = Model(str(vosk_path.resolve()))
        recognizers["vosk"] = lambda wav: transcribe(vosk, wav)
        versions["vosk"] = {"version": version("vosk"), "model": vosk_path.name}

    recovery, recognition = [], []
    for case in cases:
        original = (EVALUATION / case["cohort"] / f"{case['id']}.wav").read_bytes()
        if sha256(original).hexdigest() != case["source_sha256"]:
            raise ValueError(f"WAV manifest mismatch for {case['id']}")
        for condition, playback, metadata in _audio_variants(case, original):
            if metadata is not None:
                recovery.append({"cohort": case["cohort"], "id": case["id"], "condition": condition,
                                 "intervals": len(case["spans"]), **metadata})
            for model, recognize in recognizers.items():
                recognition.append(_score(case, model, condition, recognize(playback)))
        print(f"{case['id']} evaluated", flush=True)

    summary = {"manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(), "utterances": len(cases),
               "two_interval_utterances": sum(len(case["spans"]) == 2 for case in cases),
               "recovery_checks": checks, "asr_models": versions, "asr_input": "audible single-WAV carrier",
               **summarize(recovery, recognition)}
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("recovery", recovery), ("recognition", recognition)):
        if not rows:
            continue
        with (output / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("prepare")
    make.add_argument("--alignments", nargs=2, type=Path, required=True, metavar=("CLEAN", "OTHER"))
    make.add_argument("--manifest", type=Path, required=True)
    run = commands.add_parser("evaluate")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--whisper-model", type=Path)
    run.add_argument("--vosk-model", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.alignments, args.manifest)
    else:
        evaluate(args.manifest, args.output, args.whisper_model, args.vosk_model)
