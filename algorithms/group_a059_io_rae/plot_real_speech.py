"""Plot paired results for natural speech, keeping text and storage metrics separate."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_real_aliases import DATA, MODELS, read
from verify_real_speech import rows


def render(output):
    study = read(DATA / "real_results/summary.json")
    stats = study["results"]
    groups = ["clean", "adaptive", "mute", "spoken"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    colors = ["#226182", "#cb622c", "#19856d"]
    for index, model in enumerate(MODELS):
        for axis, conditions, key in ((axes[0, 0], groups, "keyword_hit"),
                                      (axes[0, 1], ["initial", "spoken"], "alias_hit")):
            values = [stats[f"combined/{model}/{condition}"][key] for condition in conditions]
            bars = axis.bar(np.arange(len(values)) + (index - 1) * .25, values, width=.24,
                            color=colors[index], label=("Whisper", "Vosk", "Wav2Vec2")[index])
            axis.bar_label(bars, padding=2, fontsize=9)
    axes[0, 0].set_xticks(range(4), ["Original", "Adaptive", "Mute", "Spoken alias"])
    axes[0, 0].set_title("Original phrase still recognized")
    axes[0, 1].set_xticks(range(2), ["First candidate", "Text reranking"])
    axes[0, 1].set_title("Audible substitute recognized")
    for axis in axes[0]:
        axis.set_ylim(0, study["attempted"] + 8)
        axis.set_ylabel("Utterances")
        axis.legend(ncols=3, loc="upper right", fontsize=8)
    for index, (folder, label) in enumerate((("real_bounded", "Raw + zlib"), ("real_predictive", "Predictive option"))):
        distribution = read(DATA / folder / "summary.json")["widths"]
        bars = axes[1, 0].bar(np.arange(1, 6) + (index - 0.5) * 0.36,
                              [distribution.get(str(i), 0) for i in range(1, 6)],
                              width=.35, label=label, color=colors[index])
        axes[1, 0].bar_label(bars, padding=2, fontsize=9)
    axes[1, 0].set_xticks(range(1, 6), ["1", "2", "3", "4", "5 (overflow)"])
    axes[1, 0].set(title="Bits required per sample", ylabel="Utterances", ylim=(0, 34))
    axes[1, 0].legend(fontsize=9)
    quality = rows(DATA / "real_predictive/cases.csv")
    transcripts = {row["id"]: row for row in rows(DATA / "real_predictive/asr.csv")}
    ordered = sorted(quality, key=lambda row: float(row["recovery_snr"]))
    for flag, label, color in (("True", "Same transcript", colors[0]), ("False", "Changed transcript", colors[1])):
        indices = [i for i, row in enumerate(ordered) if transcripts[row["id"]]["transcript_equal"] == flag]
        axes[1, 1].scatter(indices, [float(ordered[i]["recovery_snr"]) for i in indices], color=color,
                           label=f"{label} ({len(indices)})", s=26)
    axes[1, 1].set(title="Wav2Vec2 after bounded recovery", ylabel="Recovery SNR (dB)",
                   xlabel="Utterances in order of increasing SNR")
    axes[1, 1].legend(fontsize=9)
    for axis in axes.flat:
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.22)
    fig.suptitle(f"LibriSpeech   |   {study['processed']} recordings from {study['speakers']} speakers", fontsize=16)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    render(parser.parse_args().output)
