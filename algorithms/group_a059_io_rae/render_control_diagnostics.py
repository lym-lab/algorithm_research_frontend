"""Plot fixed-signal sampling and audible target-metric controls."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


EVALUATION = Path(__file__).resolve().parent / "evaluation"


def render(evaluation, output):
    with (evaluation / "block_sampling" / "cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        sampling = list(csv.DictReader(stream))
    scores = json.loads((evaluation / "target_metric_controls" / "summary.json").read_text(encoding="utf-8"))
    fig, (signal_axis, tsr_axis, twer_axis) = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    signal_labels = {"low_tone_200hz": "200 Hz", "high_tone_4000hz": "4 kHz", "mixed_tones": "Mixed tones",
                     "alternating_pcm": "Alternating samples"}
    for (key, label), marker in zip(signal_labels.items(), ("o", "s", "^", "x"), strict=True):
        group = [row for row in sampling if row["fixed_signal"] == key]
        signal_axis.plot([int(row["block_size"]) for row in group],
                         [float(row["fraction_energy_retained"]) for row in group], marker=marker, label=label)
    signal_axis.set(title="Block averaging on fixed signals", xlabel="Samples per block", ylabel="Energy retained",
                    xticks=range(1, 6))
    signal_axis.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncols=2, frameon=False)

    conditions = ("original", "muted", "audible_target")
    for model, label, color, offset in (("whisper", "Whisper", "#285a8a", -0.18), ("vosk", "Vosk", "#b84b2c", 0.18)):
        group = scores["recognizers"][model]
        for axis, field in ((tsr_axis, "tsr_control"), (twer_axis, "twer_span_control")):
            positions = [index + offset for index in range(len(conditions))]
            values = [group[condition][field] for condition in conditions]
            bars = axis.bar(positions, values, color=color, width=0.32, label=label)
            labels = [f"{value * 100:.2f}".rstrip("0").rstrip(".") + "%" for value in values]
            axis.bar_label(bars, labels=labels, padding=2, fontsize=8)
    tsr_axis.set_title("Complete phrase in full transcript")
    twer_axis.set_title("Word error in target excerpt")
    for axis in (tsr_axis, twer_axis):
        axis.set_xticks(range(len(conditions)), ("Original", "Muted", "Spoken\ntarget"))
        axis.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncols=2, frameon=False)
    for axis in (signal_axis, tsr_axis, twer_axis):
        axis.set_ylim(0, 1.12)
        axis.set_yticks((0, 0.25, 0.5, 0.75, 1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Fixed-signal ablation and ASR controls ({scores['controls']} utterances per ASR condition)")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION)
    parser.add_argument("--output", type=Path, default=EVALUATION / "case_figures" / "block_and_metric_controls.png")
    args = parser.parse_args()
    render(args.evaluation, args.output)
