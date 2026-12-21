"""Recount exact target matches in the annotated LibriSpeech trials."""
import csv
from collections import Counter
from pathlib import Path


def contains(text, phrase):
    return f" {phrase} " in " " + " ".join(text.split()) + " "


def main():
    total, retained = Counter(), Counter()
    hits = {}
    with Path(__file__).with_name("keyword_trials.csv").open(encoding="utf-8", newline="") as data:
        for row in csv.DictReader(data):
            trial = row["utterance"], row["seed"]
            category, target = row["category"], row["keyword"]
            total.setdefault(category, 0)
            if not contains(row["reference"], target):
                raise ValueError(f"Missing reference target {target} in {trial}")
            if float(row["cer"]) <= 0.5 or not contains(row["clean"], target):
                continue
            kept = contains(row["protected"], target)
            total[category] += 1
            retained[category] += kept
            hits[trial] = hits.get(trial, False) or kept

    print("涉及录音数", len({uid for uid, _ in hits}))
    print(f"仍能识别至少一项的测试次数 {sum(hits.values())}/{len(hits)}")
    print(f"保留的目标数 {sum(retained.values())}/{sum(total.values())}")
    for category, count in total.items():
        print(category, f"{retained[category]}/{count}" if count else "无符合条件的样本")


if __name__ == "__main__":
    main()
