"""Greedy CTC verification of fixed-size carriers against their original recordings."""

import argparse
import csv
from pathlib import Path

from bounded_alias_recovery import restore_alias
from evaluate_asr import tokens, word_edits
from evaluate_author_samples import wav2vec
from evaluate_real_aliases import DATA, DEMO_PASSWORD, read, score


def evaluate(model, folder, output):
    recognize = wav2vec(model, DATA / "author_samples/vocab.json")
    cases = read(DATA / "real_ranked/plan.json")
    rows = []
    for item in cases:
        name = item["id"] + ".wav"
        clean = (DATA / item["cohort"] / name).read_bytes()
        carrier = (folder / name).read_bytes()
        recovered = restore_alias(carrier, DEMO_PASSWORD)
        original_text = recognize(clean)
        public_text = recognize(carrier)
        restored_text = recognize(recovered)
        source = tokens(item["context"].replace("[MASK]", item["keyword"]))
        rows.append({"id": item["id"], "clean": original_text, "carrier": public_text, "restored": restored_text,
                     "transcript_equal": tokens(original_text) == tokens(restored_text),
                     "original_edits": word_edits(source, tokens(original_text)),
                     "restored_edits": word_edits(source, tokens(restored_text)), "words": len(source),
                     **score(item, public_text, "spoken")})
        if len(rows) % 8 == 0:
            print(len(rows), flush=True)
    with output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for key in ("transcript_equal", "original_edits", "restored_edits", "words", "alias_hit", "keyword_hit"):
        print(key, sum(item[key] for item in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--folder", type=Path, default=DATA / "real_predictive")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.model, args.folder, args.output)
