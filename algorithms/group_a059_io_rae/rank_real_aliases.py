"""Filter Qwen text alternatives by vocabulary and rank sentence embeddings offline."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from evaluate_keybert import _embeddings
from evaluate_text_candidates import _run, _score
from prepare_spoken_aliases import ROOT


def rank(args):
    source = args.source
    plans = json.loads((source / "plan.json").read_text(encoding="utf-8"))
    withheld = json.loads((source / "withheld.json").read_text(encoding="utf-8"))
    vocabulary = {line.split()[0] for line in args.dictionary.read_text(encoding="utf-8").splitlines() if line.strip()}
    texts, kept = [], []
    for item in plans:
        generation = item["generation"]
        choices = generation["accepted_candidates"].copy()
        item["initial_alias"] = item["alias"]
        item["retries"] = []
        for attempt in range(4):
            valid = [phrase for phrase in choices if set(phrase.split()) <= vocabulary]
            if valid or attempt == 3:
                break
            answer = _run(args.runner.resolve(), args.weights.resolve(), item["context"], True,
                          seed=2030 + attempt, temperature=0.8, used=choices)
            item["retries"].append(answer)
            new = _score(answer, item["keyword"], item["context"])["accepted_candidates"]
            choices = list(dict.fromkeys(choices + new))
        if not valid:
            withheld.append({"id": item["id"], "reason": "no dictionary match", "trace": item})
            continue
        item["valid"] = valid
        texts.extend(item["context"].replace("[MASK]", phrase) for phrase in [item["keyword"], *valid])
        kept.append(item)
    embeddings = iter(_embeddings(texts, args.encoder))
    for item in kept:
        reference = next(embeddings)
        scores = {phrase: float(reference @ next(embeddings)) for phrase in item["valid"]}
        item["similarity"] = scores
        item["alias"] = max(scores, key=scores.get)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {"dictionary_sha256": sha256(args.dictionary.read_bytes()).hexdigest(),
                "encoder_sha256": sha256((args.encoder / "model.onnx").read_bytes()).hexdigest(),
                "qwen_sha256": sha256(args.weights.read_bytes()).hexdigest(),
                "initial_out_of_vocabulary": sum(not set(row["initial_alias"].split()) <= vocabulary for row in plans)}
    for name, records in (("plan", kept), ("withheld", withheld), ("metadata", metadata)):
        (args.output / (name + ".json")).write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(len(kept), len(withheld), sum(item["initial_alias"] != item["alias"] for item in kept), flush=True)
    subprocess.run(["powershell.exe", "-NoProfile", "-File", str(ROOT / "speak_candidates.ps1"),
                    "-Folder", str(args.output.resolve()), "-LibriSpeech"], check=True, timeout=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "dictionary", "weights", "runner", "encoder", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    rank(parser.parse_args())
