"""Paired KeyBERT-style ranking with reference and actual ASR transcripts."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

from evaluate_asr import contains_phrase, tokens
from evaluate_keybert import _rank
from evaluate_paper_components import EVALUATION


def evaluate(model, output):
    with (model / "model.onnx").open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    pinned = json.loads((EVALUATION / "keybert_results" / "summary.json").read_text(encoding="utf-8"))
    if digest != pinned["model_sha256"]:
        raise ValueError("Unexpected embedding model")
    inputs = []
    for cohort in ("heldout", "heldout_other"):
        cases = json.loads((EVALUATION / cohort / "manifest.json").read_text(encoding="utf-8"))["cases"]
        with (EVALUATION / (cohort + "_results") / "cases.csv").open(encoding="utf-8-sig", newline="") as stream:
            clean = {(row["id"], row["recognizer"]): row["transcript"] for row in csv.DictReader(stream)
                     if row["condition"] == "clean"}
        for case in cases:
            for source in ("reference", "whisper", "vosk"):
                text = case["reference"] if source == "reference" else clean[case["id"], source]
                inputs.append((cohort, case, source, text))
    rows = []
    predictions = _rank([item[3] for item in inputs], model)
    for (cohort, case, source, text), ranked in zip(inputs, predictions, strict=True):
        target = tokens(case["phrase"])
        # The n-gram tokenizer can omit one-letter words. Exclude suggestions absent from the input.
        available = [phrase for phrase, _ in ranked if contains_phrase(tokens(text), tokens(phrase))]
        rank = next((index for index, phrase in enumerate(available, 1) if tokens(phrase) == target), None)
        rows.append({"cohort": cohort, "id": case["id"], "source": source, "phrase": case["phrase"],
                     "transcript": text, "present": contains_phrase(tokens(text), target), "rank": rank,
                     "suggestions": json.dumps(available)})
    summary = {"model_sha256": digest, "label": "preselected midpoint bigram, not a semantic salience annotation",
               "sources": {}}
    for source in ("reference", "whisper", "vosk"):
        group = [row for row in rows if row["source"] == source]
        summary["sources"][source] = {"utterances": len(group), "present": sum(row["present"] for row in group),
                                      "top1": sum(row["rank"] == 1 for row in group),
                                      "top5": sum(row["rank"] is not None for row in group)}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=EVALUATION / "keyword_inputs")
    args = parser.parse_args()
    evaluate(args.model, args.output)
