"""Evaluate local text-only replacement suggestions on public course fixtures."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess

from evaluate_asr import tokens
from evaluate_paper_components import EVALUATION


MODEL_REPOSITORY = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
MODEL_REVISION = "9217f5db79a29953eb74d5343926648285ec7e67"
MODEL_SHA256 = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
GRAMMAR = r'''root ::= "[" ws candidate ws "," ws candidate ws "," ws candidate ws "]" ws
candidate ::= "\"" word " " word "\""
word ::= [A-Za-z] [A-Za-z]+
ws ::= [ \t\n]*'''
TWO_WORDS = re.compile(r"[a-z]{2,} [a-z]{2,}")
CODE_NAME_GRAMMAR = r'''root ::= "[" ws "\"" first-color " " noun "\"" ws "," ws "\"" second-color " " noun "\"" ws "," ws "\"" third-color " " noun "\"" ws "]" ws
first-color ::= "crimson" | "teal" | "umber"
second-color ::= "violet" | "amber" | "cyan"
third-color ::= "indigo" | "bronze" | "scarlet"
noun ::= "kite" | "meadow" | "dune" | "pebble" | "reef" | "cloud" | "fern" | "harbor"
ws ::= [ \t\n]*'''


def examples(clean_manifest):
    for cohort, path, limit in (("synthetic", EVALUATION / "corpus" / "manifest.json", 8),
                                ("public_reading", clean_manifest, 8)):
        for case in json.loads(path.read_text(encoding="utf-8"))["cases"][:limit]:
            target = " ".join(tokens(case["phrase"]))
            original = " ".join(tokens(case["reference"]))
            tagged, occurrences = re.subn(r"\b" + re.escape(target) + r"\b", "[MASK]", original)
            if occurrences != 1:
                raise ValueError(f"Expected one annotated phrase in {case['id']}")
            yield cohort, case["id"], target, tagged


def _prompt(masked_context, already_used=(), codename=False):
    system = ("You produce alternative wording for anonymized English text. Fill only [MASK]. "
              "Return just a JSON array of exactly three different lowercase two-word English phrases. "
              "Each phrase should fit the grammar of the sentence. Use ordinary words and avoid personal names. "
              "Never repeat a phrase already present in the sentence. "
              'For “the delivery reference is [MASK]”, return ["silver leaf","velvet comet","maple ridge"]. '
              'For “the workers [MASK] after lunch”, return ["resumed packing","finished repairs","started cleaning"].')
    exclusions = " Avoid these earlier suggestions: " + ", ".join(already_used) + "." if already_used else ""
    label = " The blank stands for a fictional codename of the form color plus noun." if codename else ""
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\nSentence: {masked_context}.{label}{exclusions}<|im_end|>\n<|im_start|>assistant\n")


def _run(binary, model, context, enforce, seed=2026, temperature=0, used=(), codename=False):
    args = [str(binary), "-m", str(model), "--no-conversation", "--no-display-prompt",
            "--temp", str(temperature), "--seed", str(seed), "-c", "768", "-n", "80", "-t", "4", "-ngl", "0",
            "-p", _prompt(context, used, codename)]
    if enforce:
        args += ["--grammar", CODE_NAME_GRAMMAR if codename else GRAMMAR]
    result = subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace", timeout=90)
    if result.returncode:
        raise RuntimeError(f"llama-completion exited {result.returncode}: {result.stderr[-650:]}")
    answer = result.stdout.strip().removesuffix("[end of text]").strip()
    if not answer:
        raise RuntimeError("The inference runtime returned an empty response")
    return answer


def _score(answer, target, context):
    try:
        raw = json.loads(answer)
    except json.JSONDecodeError:
        raw = None
    array = isinstance(raw, list) and len(raw) == 3 and all(isinstance(item, str) for item in raw)
    items = [item.strip().casefold() for item in raw] if array else []
    two_words = [item for item in items if TWO_WORDS.fullmatch(item)]
    private_tokens = set(target.split())
    context_words = context.casefold().split()
    context_bigrams = {first + " " + second for first, second in zip(context_words, context_words[1:])}
    safe = list(dict.fromkeys(item for item in two_words
                              if private_tokens.isdisjoint(item.split()) and item not in context_bigrams))
    return {"json_array_of_three_strings": array, "well_formed_two_word_candidates": len(two_words),
            "distinct_accepted_candidates": len(safe), "accepted_candidates": safe}


def _guarded(binary, model, context, target):
    accepted = []
    attempts = []
    for attempt in range(3):
        answer = _run(binary, model, context, True, 2026 + attempt, 0.6, accepted)
        score = _score(answer, target, context)
        attempts.append((answer, score))
        accepted = list(dict.fromkeys(accepted + score["accepted_candidates"]))[:3]
        if len(accepted) == 3:
            break
    return {"model_output": json.dumps([answer for answer, _ in attempts]), "attempts": len(attempts),
            "json_array_of_three_strings": all(score["json_array_of_three_strings"] for _, score in attempts),
            "well_formed_two_word_candidates": sum(score["well_formed_two_word_candidates"] for _, score in attempts),
            "distinct_accepted_candidates": len(accepted), "accepted_candidates": accepted}


def evaluate(binary, model, manifest, output):
    binary, model = binary.resolve(), model.resolve()
    with model.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    if checksum != MODEL_SHA256:
        raise ValueError("Unexpected Qwen weight digest")
    release = subprocess.run([str(binary), "--version"], capture_output=True, check=True, encoding="utf-8",
                             errors="replace", timeout=15)
    rows = []
    for cohort, case_id, target, context in examples(manifest):
        base = {"cohort": cohort, "id": case_id, "masked_input": context, "reference_target_for_scoring": target}
        for mode, enforce in (("prompt_only", False), ("json_grammar", True)):
            answer = _run(binary, model, context, enforce)
            score = _score(answer, target, context)
            rows.append({**base, "mode": mode, "model_output": answer, "attempts": 1, **score})
        rows.append({**base, "mode": "guarded_sampling", **_guarded(binary, model, context, target)})
        if cohort == "synthetic":
            answer = _run(binary, model, context, True, codename=True)
            rows.append({**base, "mode": "typed_codename", "model_output": answer, "attempts": 1,
                         **_score(answer, target, context)})
        print(f"{case_id} evaluated", flush=True)

    summary = {"model_repository": MODEL_REPOSITORY, "revision": MODEL_REVISION, "weight_sha256": checksum,
               "runtime": (release.stdout + release.stderr).strip(), "device": "CPU",
               "conditioning": "masked public transcript only",
               "scoring": "structure, diversity, target token exclusion, exact context bigram exclusion",
               "typed_codename": "synthetic cases have known label type; constrained to disjoint color groups and a fixed noun list",
               "cohorts": {}}
    for cohort in ("synthetic", "public_reading"):
        summary["cohorts"][cohort] = {}
        for mode in dict.fromkeys(row["mode"] for row in rows if row["cohort"] == cohort):
            group = [row for row in rows if (row["cohort"], row["mode"]) == (cohort, mode)]
            candidates = {phrase for row in group for phrase in row["accepted_candidates"]}
            summary["cohorts"][cohort][mode] = {"cases": len(group), "valid_json_arrays": sum(
                row["json_array_of_three_strings"] for row in group), "cases_with_three_distinct_accepted": sum(
                row["distinct_accepted_candidates"] == 3 for row in group), "unique_accepted_candidates": len(candidates),
                "attempts": sum(row["attempts"] for row in group)}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows({**row, "accepted_candidates": json.dumps(row["accepted_candidates"])} for row in rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=EVALUATION / "heldout" / "manifest.json")
    parser.add_argument("--output", type=Path, default=EVALUATION / "text_candidates")
    args = parser.parse_args()
    evaluate(args.runner, args.model, args.manifest, args.output)
