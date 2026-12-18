"""Recompute phrase and individual-word matches from recorded ASR transcripts."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from evaluate_asr import contains_joined_phrase, tokens, word_edits


EVALUATION = Path(__file__).resolve().parent / "evaluation"
MODELS = ("whisper", "vosk")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score(case, transcript):
    public = tokens(case["public_reference"])
    words = tokens(transcript)
    phrases = [tokens(span["phrase"]) for span in case["spans"]]
    target_words = {word for phrase in phrases for word in phrase}
    unique_words = target_words.difference(public)
    matched = set(words).intersection(target_words)
    return {
        "full_hits": sum(contains_joined_phrase(words, phrase) for phrase in phrases),
        "any_word": bool(matched),
        "eligible_unique": bool(unique_words),
        "unique_word": bool(unique_words.intersection(words)),
        "excess_word": bool(target_words.intersection(Counter(words) - Counter(public))),
        "public_edits": word_edits(public, words),
        "public_words": len(public),
    }


def evaluate(root):
    manifest = root / "multispan_alignment" / "manifest.json"
    cases = {case["id"]: case for case in read_json(manifest)["cases"]}
    run = read_json(root / "automatic_privacy" / "playback.json")
    assert run["manifest_sha256"] == sha256(manifest.read_bytes()).hexdigest()
    assert len(run["rows"]) == len(cases) == 48
    assert {row["id"] for row in run["rows"]} == cases.keys()
    accepted = {row["id"] for row in run["rows"] if row["playback"]}
    outcomes = Counter()
    records = []

    def record(case, group, condition, model, transcript):
        records.append({"id": case["id"], "cohort": case["cohort"], "group": group,
                        "condition": condition, "model": model, **score(case, transcript)})

    for row in run["rows"]:
        case = cases[row["id"]]
        assert len(case["spans"]) == len(row["locations"]) == 2
        for item in row["locations"]:
            outcomes[item["source"] + "_" + item["status"]] += 1
        located = all(item["status"] == "located" for item in row["locations"])
        assert [result["margin_ms"] for result in row["playback"]] == ([0, 40, 80] if located else [])
        for result in row["playback"]:
            assert result["exact"] and result["mode"] in ("pcm", "riff")
            for model in MODELS:
                record(case, "paired", "auto_" + str(result["margin_ms"]), model, result[model])

    with (root / "reversible_attenuation" / "recognition.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            case = cases[row["id"]]
            record(case, "all", row["condition"], row["recognizer"], row["transcript"])
            if row["id"] in accepted and row["condition"] in ("original", "mute"):
                record(case, "paired", row["condition"], row["recognizer"], row["transcript"])

    totals = {}
    for row in records:
        key = "/".join((row["group"], row["model"], row["condition"]))
        group = totals.setdefault(key, Counter())
        group["utterances"] += 1
        for field in ("full_hits", "any_word", "eligible_unique", "unique_word", "excess_word", "public_edits", "public_words"):
            group[field] += int(row[field])
    sensitivity = {}
    for model in MODELS:
        paired = [row for row in records if row["group"] == "paired" and row["model"] == model
                  and row["condition"].startswith("auto_")]
        if not paired:
            continue
        worst = max(paired, key=lambda row: row["public_edits"])
        rates = {}
        for condition in ("auto_0", "auto_40", "auto_80"):
            group = [row for row in paired if row["condition"] == condition and row["id"] != worst["id"]]
            words = sum(row["public_words"] for row in group)
            rates[condition] = sum(row["public_edits"] for row in group) / words if words else None
        sensitivity[model] = {"largest_edit_case": worst["id"], "condition": worst["condition"],
                              "edits": worst["public_edits"], "paired_wer_excluding_same_case": rates}
    summary = {
        "posthoc_sensitivity": sensitivity,
        "attempted": len(cases), "both_located": len(accepted), "withheld": len(cases) - len(accepted),
        "location_outcomes": dict(outcomes), "verified_carriers": sum(len(row["playback"]) for row in run["rows"]),
        "definitions": {
            "paired": "Same utterances with both automatic locations found. Mute uses the reference MFA intervals.",
            "full_hits": "Count of matched target phrases, two phrases per utterance",
            "any_word": "Utterances with any target token, including words also in public text",
            "eligible_unique": "Utterances with at least one target token absent from the public reference",
            "unique_word": "Utterances with any target token that is absent from the public reference",
            "excess_word": "Utterances with any target token more frequent than in the public reference",
            "public_edits": "Word edits against public reference, including any remaining private words",
        },
        "totals": totals,
    }
    return summary, records


def save(root, output):
    summary, records = evaluate(root)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "audit.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION)
    parser.add_argument("--output", type=Path, default=EVALUATION / "automatic_privacy")
    args = parser.parse_args()
    save(args.evaluation, args.output)
