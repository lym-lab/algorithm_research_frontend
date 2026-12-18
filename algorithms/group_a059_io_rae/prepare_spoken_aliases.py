"""Prepare text-only, distinct aliases for the eight synthetic project labels."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import subprocess

from evaluate_asr import tokens
from evaluate_keybert import _rank
from evaluate_text_candidates import MODEL_SHA256, _run, _score


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evaluation"


def prepare(encoder, runner, weights, directory):
    with weights.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("Qwen weight mismatch")
    pinned = json.loads((DATA / "keybert_results/summary.json").read_text(encoding="utf-8"))
    with (encoder / "model.onnx").open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != pinned["model_sha256"]:
            raise ValueError("Encoder weight mismatch")
    cases = json.loads((DATA / "corpus/manifest.json").read_text(encoding="utf-8"))["cases"]
    with (DATA / "mfa_results/cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        timings = {row["id"]: row for row in csv.DictReader(stream) if row["status"] == "located"}
    ranked = _rank([case["reference"] for case in cases], encoder)
    plan = []
    used = set()
    for case, ranking in zip(cases, ranked, strict=True):
        phrase, score = ranking[0]
        span = timings[case["id"]]
        text = " ".join(tokens(case["reference"]))
        if phrase != span["phrase"] or text.count(phrase) != 1:
            raise ValueError("Top keyword lacks a unique matching MFA annotation")
        context = text.replace(phrase, "[MASK]")
        answer = _run(runner.resolve(), weights.resolve(), context, True, codename=True)
        candidates = _score(answer, phrase, context)["accepted_candidates"]
        alias = next((item for item in candidates if item not in used), None)
        if not alias:
            raise ValueError("No unused candidate available")
        used.add(alias)
        plan.append({"id": case["id"], "keyword": phrase, "cosine": score,
                     "start": span["mfa_start"], "end": span["mfa_end"], "context": context,
                     "candidates": candidates, "alias": alias})
        print(case["id"], phrase, alias, flush=True)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    subprocess.run(["powershell.exe", "-NoProfile", "-File", str(ROOT / "speak_candidates.ps1"),
                    "-Folder", str(directory.resolve())], check=True, timeout=90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("encoder", "runner", "weights", "directory"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    prepare(args.encoder, args.runner, args.weights, args.directory)
