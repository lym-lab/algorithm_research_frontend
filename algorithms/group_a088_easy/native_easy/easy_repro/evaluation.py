import csv
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from . import VPC_DATASETS, check_suffix


PAPER = {"dev": {"EER": 46.67, "WER": 2.71, "UAR": 64.19},
         "test": {"EER": 45.10, "WER": 2.69, "UAR": 63.43}}
ABLATIONS = {
    "table2": {"easy": (45.89, 2.70, 63.81), "no-spk": (31.84, 2.97, 45.36),
               "no-lin": (46.83, 6.21, 43.57), "no-emo": (42.38, 2.84, 60.05)},
    "table3": {"all": (5.16, 1.83, 70.07), "first": (14.68, 13.48, 32.79),
               "residual": (24.72, 26.54, 41.28), "no-speaker": (29.46, 2.72, 63.11)},
}


def evaluate(args):
    check_suffix(args.suffix)
    repo = args.vpc.resolve()
    data = (repo / args.data).resolve()
    exp = (repo / args.exp).resolve()
    datasets = VPC_DATASETS[:-1] if args.reconstruction else VPC_DATASETS
    missing = [data / f"{name}{args.suffix}" / "wav.scp" for name in datasets
               if not (data / f"{name}{args.suffix}" / "wav.scp").is_file()]
    missing.extend(exp / name for name in ("asv_orig", "asr", "ser") if not (exp / name).is_dir())
    if missing:
        raise FileNotFoundError("Missing VoicePrivacy inputs:\n" + "\n".join(map(str, missing)))
    overrides = {"anon_data_suffix": args.suffix, "data_dir": str(data), "exp_dir": str(exp)}
    pre = exp / "results_summary" / f"eval_orig{args.suffix}" / "results_orig.txt"
    post = exp / "results_summary" / f"eval_anon{args.suffix}" / "results_anon.txt"
    if args.reconstruction:
        # The upstream writer selects anon/anon rows for a basename containing 'anon'.
        pre = exp / "results_summary" / f"eval_reconstruction{args.suffix}" / "results_anon.txt"
        overrides["results_summary_path"] = str(pre)
    for stage in (("pre",) if args.reconstruction else ("pre", "post")):
        command = [args.python or sys.executable, "run_evaluation.py", "--config", f"configs/eval_{stage}.yaml",
                   "--overwrite", json.dumps(overrides)]
        if args.force:
            command.extend(["--force_compute", "True"])
        subprocess.run(command, cwd=repo, check=True)
    print(pre)
    if not args.reconstruction:
        print(post)


def read_summary(path):
    section = None
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("----"):
            section = line.strip(" -")
            continue
        row = line.split()
        if len(row) < 5 or not re.fullmatch(r"\d+", row[0]) or row[2] not in PAPER:
            continue
        dataset, split = row[1:3]
        if (section == "ASV_eval^anon results" and dataset == "libri"
                and len(row) >= 7 and row[3] in {"f", "m"} and row[4:6] == ["anon", "anon"]):
            values[split, "EER", row[3]] = float(row[6])
        elif section == "ASR results" and dataset == "libri" and row[3] == "anon":
            values[split, "WER", ""] = float(row[4])
        elif section == "SER results" and dataset == "IEMOCAP" and row[3] == "anon":
            values[split, "UAR", ""] = float(row[4])
    return values


def scored_splits(paths):
    values = {}
    for path in paths:
        values.update(read_summary(Path(path)))
    scores = {}
    for split, metrics in PAPER.items():
        scores[split] = {}
        for metric in metrics:
            keys = [(split, metric, gender) for gender in (("f", "m") if metric == "EER" else ("",))]
            if any(key not in values or not math.isfinite(values[key]) for key in keys):
                raise ValueError(f"Missing anonymized {metric} for {split} in VoicePrivacy summaries")
            scores[split][metric] = sum(values[key] for key in keys) / len(keys)
    return scores


def write_comparison(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def table1(args):
    scores = scored_splits((args.pre, args.post))
    rows = [{"split": split, "metric": metric, "paper_percent": published,
             "run_percent": round(scores[split][metric], 4), "delta_pp": round(scores[split][metric] - published, 4)}
            for split, metrics in PAPER.items() for metric, published in metrics.items()]
    write_comparison(args.output, rows)
    if args.figure is not None:
        plot_comparison(rows, args.figure, args.label)
    print(f"Wrote table 1 comparison: {args.output}")


def ablations(args):
    reference = ABLATIONS[args.table]
    rows = []
    seen = set()
    for variant, pre, post in args.run:
        if variant not in reference or variant in seen:
            raise ValueError(f"Choose each variant once from: {', '.join(reference)}")
        seen.add(variant)
        scores = scored_splits((pre, post))
        for metric, paper in zip(("EER", "WER", "UAR"), reference[variant]):
            measured = (scores["dev"][metric] + scores["test"][metric]) / 2
            rows.append({"variant": variant, "metric": metric, "paper_percent": paper,
                         "run_percent": round(measured, 4), "delta_pp": round(measured - paper, 4)})
    write_comparison(args.output, rows)
    print(f"Wrote {args.table} comparison: {args.output}")


def plot_comparison(rows, output, label):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
    for axis, metric in zip(axes, ("EER", "WER", "UAR")):
        selected = [row for row in rows if row["metric"] == metric]
        left = axis.bar([-0.18, 0.82], [row["paper_percent"] for row in selected], 0.36,
                        label="Published EASY", color="#38598b")
        right = axis.bar([0.18, 1.18], [row["run_percent"] for row in selected], 0.36,
                         label=label, color="#b05d32")
        axis.bar_label(left, fmt="%.2f", fontsize=8, padding=2)
        axis.bar_label(right, fmt="%.2f", fontsize=8, padding=2)
        axis.margins(y=0.16)
        axis.set_xticks([0, 1], ["Development", "Test"])
        axis.set_ylabel(f"{metric} (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
