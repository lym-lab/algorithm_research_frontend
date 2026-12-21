"""Score clean-speech transcriptions against a local JSONL reference manifest."""

import argparse
import json
from pathlib import Path
import unicodedata


def _load(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            label = f"{path}:{number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{label}: {exc.msg}") from exc
            if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                    or not row["id"].strip() or not isinstance(row.get("text"), str)):
                raise ValueError(f"{label}: expected nonempty string id and string text")
            if row["id"] in rows:
                raise ValueError(f"{label}: duplicate id {row['id']!r}")
            rows[row["id"]] = row["text"]
    return rows


def _normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _edits(reference, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for i, left in enumerate(reference, 1):
        next_row = [i]
        for j, right in enumerate(hypothesis, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (left != right)))
        row = next_row
    return row[-1]


def score_clean(references, hypotheses):
    if not references:
        raise ValueError("reference manifest is empty")
    missing = references.keys() - hypotheses.keys()
    extra = hypotheses.keys() - references.keys()
    if missing or extra:
        raise ValueError(f"ID mismatch: {len(missing)} missing {sorted(missing)[:3]!r}; "
                         f"{len(extra)} unexpected {sorted(extra)[:3]!r}")

    words = chars = word_edits = char_edits = 0
    for key, reference in references.items():
        reference = _normalize(reference)
        hypothesis = _normalize(hypotheses[key])
        ref_words, hyp_words = reference.split(), hypothesis.split()
        if not ref_words:
            raise ValueError(f"empty normalized reference for {key!r}")
        ref_chars, hyp_chars = "".join(ref_words), "".join(hyp_words)
        words += len(ref_words)
        chars += len(ref_chars)
        word_edits += _edits(ref_words, hyp_words)
        char_edits += _edits(ref_chars, hyp_chars)
    return {
        "utterances": len(references),
        "word_edits": word_edits, "reference_words": words, "wer": word_edits / words,
        "character_edits": char_edits, "reference_characters": chars, "cer": char_edits / chars,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--hypotheses", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = score_clean(_load(args.references), _load(args.hypotheses))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Clean scoring failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
