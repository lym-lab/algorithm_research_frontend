"""Evaluate a fixed private-phrase redaction corpus with offline ASR."""

import argparse
import csv
from hashlib import file_digest, sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
import re
from time import perf_counter

from audio_privacy import protect, recover


ROOT = Path(__file__).resolve().parent
MODEL_REVISION = "0d3d19a32d3338f10357c0889762bd8d64bbdeba"
MODEL_SHA256 = "1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a"
DEMO_PASSWORD = "synthetic-corpus-only-2026"
STATES = ("original", "protected", "recovered")


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.casefold().replace("’", "'"))


def contains_phrase(words, phrase):
    width = len(phrase)
    return any(words[i:i + width] == phrase for i in range(len(words) - width + 1))


def contains_joined_phrase(words, phrase):
    """Secondary check for changes in word boundaries, using whole tokens."""
    target = "".join(phrase)
    for start in range(len(words)):
        candidate = ""
        for word in words[start:]:
            candidate += word
            if candidate == target:
                return True
            if not target.startswith(candidate):
                break
    return False


def word_edits(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, start=1):
        current = [i]
        for j, actual in enumerate(hypothesis, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (expected != actual)))
        previous = current
    return previous[-1]


def evaluate(model_path, output):
    from faster_whisper import WhisperModel

    with (model_path / "model.bin").open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    if checksum != MODEL_SHA256:
        raise ValueError("Model file does not match the pinned tiny.en revision")
    corpus = ROOT / "evaluation" / "corpus"
    cases = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))["cases"]
    model = WhisperModel(str(model_path), device="cpu", compute_type="int8", cpu_threads=4,
                         local_files_only=True)
    rows = []
    matched_recovery = 0
    for case in cases:
        original = (corpus / case["file"]).read_bytes()
        if sha256(original).hexdigest() != case["sha256"]:
            raise ValueError(f"Unexpected input file hash for {case['id']}")
        protected, package = protect(original, case["start"], case["end"], DEMO_PASSWORD)
        restored = recover(protected, package, DEMO_PASSWORD)
        matched_recovery += restored == original
        for state, audio in zip(STATES, (original, protected, restored), strict=True):
            started = perf_counter()
            segments, _ = model.transcribe(BytesIO(audio), language="en", beam_size=5,
                                           temperature=0.0, condition_on_previous_text=False,
                                           vad_filter=False)
            transcript = " ".join(segment.text.strip() for segment in segments).strip()
            elapsed = perf_counter() - started
            reference = tokens(case["reference"])
            public_reference = tokens(case["public_reference"])
            hypothesis = tokens(transcript)
            phrase = tokens(case["phrase"])
            rows.append({"case": case["id"], "state": state, "phrase": case["phrase"],
                         "reference": case["reference"], "public_reference": case["public_reference"],
                         "transcript": transcript, "phrase_found": int(contains_phrase(hypothesis, phrase)),
                         "phrase_found_joined": int(contains_joined_phrase(hypothesis, phrase)),
                         "edits_full": word_edits(reference, hypothesis), "words_full": len(reference),
                         "edits_public": word_edits(public_reference, hypothesis), "words_public": len(public_reference),
                         "asr_seconds": round(elapsed, 3)})
        print(f"{case['id']}: three states evaluated", flush=True)

    detected_clean = {row["case"] for row in rows if row["state"] == "original" and row["phrase_found"]}
    summary = {"cases": len(cases), "byte_identical_recovery": matched_recovery,
               "model": "Systran/faster-whisper-tiny.en", "model_revision": MODEL_REVISION,
               "model_sha256": checksum,
               "python": platform.python_version(), "faster_whisper": version("faster-whisper"),
               "ctranslate2": version("ctranslate2"), "pyav": version("av"),
               "compute": "CPU int8, 4 threads", "states": {}}
    for state in STATES:
        subset = [row for row in rows if row["state"] == state]
        summary["states"][state] = {
            "phrase_hits": sum(row["phrase_found"] for row in subset),
            "phrase_hits_joined": sum(row["phrase_found_joined"] for row in subset),
            "hits_on_original_detected_cases": sum(row["phrase_found"] for row in subset if row["case"] in detected_clean),
            "original_detected_cases": len(detected_clean),
            "wer_full": sum(row["edits_full"] for row in subset) / sum(row["words_full"] for row in subset),
            "wer_public": sum(row["edits_public"] for row in subset) / sum(row["words_public"] for row in subset),
        }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "transcripts.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Use a pre-downloaded model directory")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation" / "results")
    args = parser.parse_args()
    model_dir = args.model_dir
    if model_dir is None:
        from faster_whisper.utils import download_model

        model_dir = Path(download_model("tiny.en", revision=MODEL_REVISION,
                                        cache_dir=str(ROOT / ".asr-cache")))
    evaluate(model_dir, args.output)
