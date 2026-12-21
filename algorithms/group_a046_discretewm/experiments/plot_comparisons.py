"""Plot matched public-model results and validation quality against the QIM step."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .visualize import read


def match_key(row):
    return tuple(row[key] for key in (
        "official_subset", "sample", "trial", "bits", "condition", "crop_start_sample", "expected_bits",
        "attack_parameters", "attack_seed",
    ))


def compare(results, output):
    paper = read(results / "paper_protocol.csv")
    wavmark = read(results / "wavmark_public.csv")
    keyed = {match_key(row): row for row in paper}
    matched = [keyed[match_key(row)] for row in wavmark]
    validation = read(results / "capacity_validation.csv")
    order = ("clean","gaussian","scale90","resample_half","resample_double","mp3_64","median3","lowpass5k","echo")
    short_labels = ("Clean", "Noise", "Gain", "Half SR", "Double SR", "MP3", "Median", "Low-pass", "Echo")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.9), layout="constrained", gridspec_kw={"width_ratios":[2,1]})
    x = np.arange(len(order))
    for delta, group, label, color in (
        (-.17, matched, "DCT-QIM", "#b56444"),(.17, wavmark, "WavMark low-level", "#276d80"),
    ):
        restored = [sum(r["complete_recovery"]=="1" for r in group if r["condition"]==name) for name in order]
        bars = left.bar(x+delta, restored, .32, color=color, label=label)
        left.bar_label(bars, fontsize=8)
    left.set_xticks(x, short_labels, rotation=30, ha="right")
    left.set(title="Same one-second hosts and 32 payload bits", ylabel="Complete recoveries per 20 requests", ylim=(0,25))
    left.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5,1.02), ncol=2)
    for bits,color in (("8","#276d80"),("32","#b56444")):
        steps = (0.2,.28,.42)
        quality = [
            mean(float(r["snr_db"]) for r in validation if r["snr_db"] and r["bits"]==bits
                 and float(r["strength"])==step and r["condition"]=="clean"
                 and r["length_request_s"]=="full" and r["payload_kind"]=="random")
            for step in steps
        ]
        right.plot(steps, quality, marker="o", label=f"{bits} bits", color=color)
    right.set(title="Step sweep on dev-clean validation", xlabel="DCT-QIM step", ylabel="Clean waveform SNR (dB)")
    right.legend(frameon=False)
    for axis in (left,right):
        axis.spines[["top","right"]].set_visible(False)
        axis.grid(axis="y",alpha=.20)
    fig.suptitle("A046 public-model comparison and baseline quality", fontsize=13, fontweight="semibold")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.results, args.output)


if __name__ == "__main__":
    main()
