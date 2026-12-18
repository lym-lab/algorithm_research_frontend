"""Visualize two-interval protection, recovery cost, and phrase recognition."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from audio_privacy import decode_wav
from evaluate_reversible_attenuation import EVALUATION, PASSWORD
from reversible_attenuation import Interval, protect_intervals, recover_intervals


def render(evaluation, output):
    summary = json.loads((evaluation / "reversible_attenuation" / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((evaluation / "multispan_alignment" / "manifest.json").read_text(encoding="utf-8"))
    case = next(case for case in manifest["cases"] if len(case["spans"]) == 2)
    source = (evaluation / case["cohort"] / f"{case['id']}.wav").read_bytes()
    intervals = [Interval(span["first"], span["last"], 30) for span in case["spans"]]
    attenuated, packet = protect_intervals(source, intervals, PASSWORD)
    recovered = recover_intervals(attenuated, packet, PASSWORD)
    audio = decode_wav(source)
    timestep = 1 / audio.rate
    timeline = np.arange(audio.frames) * timestep
    fig = plt.figure(figsize=(10, 8), layout="constrained")
    grid = fig.add_gridspec(5, 2, height_ratios=(1.25, 1, 0.85, 0.85, 0.85))
    size_plot = fig.add_subplot(grid[:2, 0])
    phrase_plot = fig.add_subplot(grid[:2, 1])
    conditions = ("alpha_5", "alpha_30", "mute")
    labels = ("Divide by 5", "Divide by 30", "Mute")
    cost = [summary["recovery"][condition]["sum_package_to_full_wav_ratio"] for condition in conditions]
    bars = size_plot.bar(labels, cost, color="#167d70", width=0.56)
    size_plot.bar_label(bars, labels=[f"{value:.1%}" for value in cost], padding=3)
    size_plot.set(title="Encrypted recovery package size", ylabel="Fraction of full-WAV package",
                  ylim=(0, max(cost) * 1.3))
    size_plot.yaxis.set_major_formatter(PercentFormatter(1))
    for index, (model, display) in enumerate((("whisper", "Whisper"), ("vosk", "Vosk"))):
        scores = summary["recognizers"][model]
        baseline = scores["original"]["phrase_hits"]
        hits = [scores[condition]["hits_on_clean_recognized_targets"] for condition in conditions]
        offsets = np.arange(3) + (index - 0.5) * 0.34
        bars = phrase_plot.bar(offsets, np.asarray(hits) / baseline, width=0.33, label=display)
        phrase_plot.bar_label(bars, labels=[f"{hit}/{baseline}" for hit in hits], padding=3, fontsize=8)
    phrase_plot.set_xticks(np.arange(3), labels)
    phrase_plot.set(title="Phrases still recognized in the carrier", ylabel="Fraction of clean recognized phrases", ylim=(0, 1.1))
    phrase_plot.yaxis.set_major_formatter(PercentFormatter(1))
    phrase_plot.legend(loc="upper right", frameon=False)
    fig.suptitle(f"Reversible multi-interval attenuation on {summary['utterances']} LibriSpeech utterances")

    wave_axis = None
    for index, (label, wav) in enumerate((("Original", source), ("Attenuated PCM", attenuated), ("Exact recovery", recovered))):
        wave_axis = fig.add_subplot(grid[index + 2, :], sharex=wave_axis)
        samples = np.frombuffer(decode_wav(wav).pcm, dtype="<i2") / 32768
        wave_axis.plot(timeline, samples, color="#285a8a", linewidth=0.5)
        for span in case["spans"]:
            wave_axis.axvspan(span["first"] * timestep, span["last"] * timestep, alpha=0.17, color="#b84b2c")
        wave_axis.set(ylim=(-0.9, 0.9), xlim=(0, timeline[-1]), ylabel=label)
        wave_axis.tick_params(labelbottom=index == 2)
        if index == 0:
            wave_axis.set_title(f"Example {case['id']} with two separately marked intervals")
    wave_axis.set_xlabel("Time (s)")
    for axis in (size_plot, phrase_plot):
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION)
    parser.add_argument("--output", type=Path, default=EVALUATION / "case_figures" / "reversible_attenuation.png")
    args = parser.parse_args()
    render(args.evaluation, args.output)
