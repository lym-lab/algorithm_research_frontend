"""Prepare a seeded 4000/1000 split and official test-clean from local LibriSpeech.

Uses lossless FLAC -> PCM16 conversion, lowercase text (recorded explicitly).
Downloads are separate and never triggered by this module.
"""
import argparse
import json
from pathlib import Path
import random
import numpy as np
from .protocol import file_hash
from .prepare import validate_manifests


def collect(root, output):
    import soundfile as sf
    root, output = Path(root).resolve(), Path(output).resolve()
    items = []
    for text_file in sorted(root.rglob("*.trans.txt")):
        for line in text_file.read_text().splitlines():
            identifier, text = line.split(" ", 1)
            source = text_file.parent / (identifier + ".flac")
            if not source.exists():
                raise FileNotFoundError(source)
            target = output / "wav" / (identifier + ".wav")
            # Do not silently trust a stale converted WAV on rerun.
            samples, rate = sf.read(str(source), dtype="int16")
            if rate != 16000 or samples.ndim != 1 or len(samples) == 0:
                raise ValueError("LibriSpeech audio must be mono, nonempty and 16kHz")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                old, old_rate = sf.read(str(target), dtype="int16")
                if old_rate != rate or not np.array_equal(old, samples):
                    raise ValueError("existing WAV differs from source: " + str(target))
            else:
                sf.write(str(target), samples, rate, subtype="PCM_16")
            items.append({"id": identifier, "audio": "wav/" + target.name, "text": text.lower().strip(),
                          "speaker": identifier.split("-")[0], "source_flac_sha256": file_hash(source)})
    if not items or len({r["id"] for r in items}) != len(items):
        raise ValueError("empty dataset or duplicate LibriSpeech IDs")
    return items


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-root", type=Path)
    p.add_argument("--test-clean-root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-count", type=int, default=4000)
    p.add_argument("--test-count", type=int, default=1000)
    args = p.parse_args()
    if not args.train_root and not args.test_clean_root:
        p.error("provide a LibriSpeech subset directory")
    args.output.mkdir(parents=True, exist_ok=True)
    splits = {}
    if args.train_root:
        if min(args.train_count, args.test_count) <= 0:
            p.error("positive split counts required")
        rows = collect(args.train_root, args.output)
        random.Random(args.seed).shuffle(rows)
        if len(rows) < args.train_count + args.test_count:
            raise ValueError("not enough samples for requested split")
        for split, part in (("train", rows[:args.train_count]),
                            ("test", rows[args.train_count:args.train_count + args.test_count])):
            splits[split] = args.output / (split + ".jsonl")
            write_rows(splits[split], part)
    if args.test_clean_root:
        splits["test_clean"] = args.output / "test_clean.jsonl"
        write_rows(splits["test_clean"], collect(args.test_clean_root, args.output))
    report = validate_manifests(splits)
    report.update({"seed": args.seed, "text_normalization": "lowercase, strip only; spaces preserved",
                   "split": "seeded random utterances, not speaker-disjoint; paper exact IDs unavailable",
                   "manifest_sha256": {k: file_hash(v) for k, v in splits.items()}})
    (args.output / "split.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
