"""Rank real speech keywords, read MFA word tiers and synthesize masked-text Qwen suggestions."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import subprocess

from audio_privacy import decode_wav
from evaluate_asr import tokens
from evaluate_keybert import _rank
from evaluate_mfa import _word_timestamps
from evaluate_text_candidates import MODEL_SHA256, _guarded
from locate_phrase import match_span, padded_interval
from prepare_spoken_aliases import DATA, ROOT


def prepare(args):
    expected = json.loads((DATA / "keybert_results/summary.json").read_text(encoding="utf-8"))
    for path, digest in ((args.encoder / "model.onnx", expected["model_sha256"]), (args.weights, MODEL_SHA256)):
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Unexpected model digest")
    inputs = []
    for cohort, directory in zip(("heldout", "heldout_other"), args.alignments, strict=True):
        cases = json.loads((DATA / cohort / "manifest.json").read_text(encoding="utf-8"))["cases"]
        exports = {path.stem: path for path in directory.rglob("*.json")}
        inputs.extend((cohort, case, exports[case["id"]]) for case in cases)
    plan, withheld = [], []
    rankings = _rank([case["reference"] for _, case, _ in inputs], args.encoder)
    args.output.mkdir(parents=True, exist_ok=False)
    for (cohort, case, export), ranked in zip(inputs, rankings, strict=True):
        words = _word_timestamps(export, tokens)
        text = tokens(case["reference"])
        if [word[0] for word in words] != text:
            raise ValueError("Reference/MFA mismatch")
        for rank, (phrase, score) in enumerate(ranked, 1):
            span = match_span(words, phrase)
            if len(tokens(phrase)) == 2 and span["status"] == "located":
                break
        else:
            withheld.append({"id": case["id"], "reason": "no unique aligned bigram in top five"})
            continue
        index = next(i for i in range(len(text)-1) if text[i:i+2] == tokens(phrase))
        context = " ".join(text[:index] + ["[MASK]"] + text[index+2:])
        audio = decode_wav((DATA / cohort / case["file"]).read_bytes())
        start, end = padded_interval(audio, span, 0)
        generated = _guarded(args.runner.resolve(), args.weights.resolve(), context, phrase)
        choices = generated["accepted_candidates"]
        if not choices:
            withheld.append({"id": case["id"], "reason": "no valid candidate", "generation": generated})
            continue
        plan.append({"id": case["id"], "speaker": case["speaker"], "cohort": cohort, "keyword": phrase,
                     "rank": rank, "cosine": score, "start": start, "end": end, "context": context,
                     "alias": choices[0], "generation": generated, "sha256": case["sha256"]})
        print(len(plan), case["id"], phrase, choices[0], flush=True)
    for name, records in (("plan", plan), ("withheld", withheld)):
        (args.output / (name + ".json")).write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    subprocess.run(["powershell.exe", "-NoProfile", "-File", str(ROOT / "speak_candidates.ps1"),
                    "-Folder", str(args.output.resolve()), "-LibriSpeech"], check=True, timeout=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("encoder", "weights", "runner", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--alignments", nargs=2, type=Path, required=True)
    prepare(parser.parse_args())
