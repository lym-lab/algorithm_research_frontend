"""Prepare blind ABX trials and tabulate actual participant responses."""

import argparse
import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from report import METHODS, QUALITY_METHODS, write_csv


def prepare(manifests, full, output, seed):
    import soundfile as sf
    from distortions import resample
    rows = sorted((sample for manifest in manifests for sample in json.loads(manifest.read_text())),
                  key=lambda sample: sample["id"])
    samples = random.Random(seed).sample(rows, 10)
    audio = output / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    reference = []
    for method, folder in METHODS.items():
        for index, sample in enumerate(samples, 1):
            trial = f"{len(reference) + 1:03}"
            file = sample["id"].replace("/", "__") + ".wav"
            marked = full / "audio" / folder / file
            if not marked.is_file():
                raise FileNotFoundError(marked)
            original, rate = sf.read(sample["path"], always_2d=True, dtype="float32")
            original = resample(original.mean(axis=1), rate, 16000)
            path = audio / f"{trial}_0.wav"
            sf.write(path, original, 16000, subtype="PCM_16")
            shutil.copyfile(marked, audio / f"{trial}_1.wav")
            reference.append((trial, method, sample["id"], index))

    key = []
    for number in range(1, 21):
        rng = random.Random(seed + number)
        shuffled = reference.copy()
        rng.shuffle(shuffled)
        trials = []
        for order, (item, method, sample, _) in enumerate(shuffled, 1):
            order_flip = rng.randrange(2)
            repeated = rng.randrange(2)
            sources = [audio / f"{item}_{order_flip}.wav", audio / f"{item}_{1 - order_flip}.wav"]
            group = output / f"participant_{number:02}"
            group.mkdir(exist_ok=True)
            aliases = [group / f"{order:02}_{label}.wav" for label in ("A", "B", "X")]
            for source, destination in zip([*sources, sources[repeated]], aliases, strict=True):
                if not destination.exists():
                    destination.hardlink_to(source.resolve())
            answer = "AB"[repeated]
            trials.append([number, order, *(file.name for file in aliases), ""])
            key.append([number, order, method, sample, answer])
        write_csv(group / "responses.csv", ["participant", "trial", "a", "b", "x", "response"], trials)
    write_csv(output / "answer_key.csv", ["participant", "trial", "method", "sample", "answer"], key)


def tabulate(responses, key_file, output, seed, *, partial=False, figure=None):
    with key_file.open(encoding="utf8", newline="") as handle:
        key = {(row["participant"], row["trial"]): row for row in csv.DictReader(handle)}
    if len(key) != 1200 or len({p for p, _ in key}) != 20:
        raise ValueError("Expected the 20-listener, 1,200-trial answer key")
    if partial and figure:
        raise ValueError("The manuscript figure needs all 20 listener responses")
    results = defaultdict(lambda: defaultdict(list))
    seen = set()
    for response_file in responses:
        with response_file.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                index = row["participant"], row["trial"]
                answer = row["response"].strip().upper()
                if answer not in {"A", "B"}:
                    raise ValueError(f"Missing or invalid answer for trial {index}")
                if index in seen:
                    raise ValueError(f"Duplicate response for trial {index}")
                seen.add(index)
                if index not in key:
                    raise ValueError(f"Unknown participant or trial {index}")
                expected = key[index]
                results[expected["method"]][row["participant"]].append(answer == expected["answer"])
    submitted = {p for p, _ in seen}
    required = {index for index in key if not partial or index[0] in submitted}
    if not seen or seen != required:
        raise ValueError(f"Expected {len(required)} responses, received {len(seen)}")
    rng = np.random.default_rng(seed)
    rows = []
    for method in QUALITY_METHODS:
        people = results[method]
        if set(people) != submitted or any(len(values) != 10 for values in people.values()):
            raise ValueError(f"Expected 10 trials per person for {method}")
        scores = [np.mean(x) for x in people.values()]
        ci = ["", ""]
        if len(scores) > 1:
            boot = rng.choice(scores, size=(10000, len(scores)), replace=True).mean(axis=1)
            ci = np.quantile(boot, [0.025, 0.975]).tolist()
        rows.append([method, len(people), sum(map(len, people.values())), float(np.mean(scores)), *ci])
    write_csv(output, ["Method", "Listeners", "Rated trials", "ABX accuracy", "CI lower", "CI upper"], rows)
    if figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
        ax.axvline(50, ls="--", color="#6a7370", lw=1)
        for i, (method, _, _, score, lower, upper) in enumerate(rows):
            ax.barh(i, score * 100, height=.62, color="#588296")
            ax.errorbar(score * 100, i, xerr=[[(score-lower)*100], [(upper-score)*100]], color="#202020", capsize=3)
        ax.set(yticks=range(len(rows)), yticklabels=QUALITY_METHODS, xlim=(0, 100),
               xlabel="Correct ABX responses (%) with 95% participant-bootstrap CI")
        ax.invert_yaxis()
        fig.savefig(figure, dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["prepare", "tabulate"], required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--manifest", nargs="+", type=Path)
    parser.add_argument("--full", type=Path)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--responses", nargs="+", type=Path)
    parser.add_argument("--seed", type=int, default=260611828)
    parser.add_argument("--partial", action="store_true", help="Summarize complete submitted questionnaires")
    parser.add_argument("--figure", type=Path, help="Write Figure 3 after all 20 questionnaires are complete")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.manifest, args.full, args.out, args.seed)
    else:
        tabulate(args.responses, args.key, args.out, args.seed, partial=args.partial, figure=args.figure)


if __name__ == "__main__":
    main()
