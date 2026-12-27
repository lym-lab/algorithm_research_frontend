"""Plot paired STOI observations and save a report-ready image."""

import csv
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    output = Path(__file__).resolve().parents[1] / "outputs" / "aishell-test-results"
    with (output / "paired_results.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    pivot = {}
    for row in rows:
        pivot.setdefault(row["utterance"], {})[row["condition"]] = float(row["stoi"])
    conditions = ["clean", "gaussian_noise", "ordinary_reverb", "single_echo", "echomark"]
    labels = ["Clean", "Gaussian noise", "Reverberation", "Single echo", "EchoMark"]
    rng = random.Random(42)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for values in pivot.values():
        offset = rng.uniform(-0.13, 0.13)
        ax.plot([i + offset for i in range(5)], [values[key] for key in conditions],
                color="#65829b", linewidth=0.5, alpha=0.18, marker="o", markersize=2)
    for index, condition in enumerate(conditions):
        average = sum(row[condition] for row in pivot.values()) / len(pivot)
        ax.scatter(index, average, s=65, color="#087f70", zorder=4)
        ax.annotate(f"{average:.3f}", (index, average), xytext=(8, -15),
                    textcoords="offset points", color="#075e53", fontweight="bold")
    speakers = len({row["speaker"] for row in rows})
    ax.set(title=f"AISHELL-1 test subset: {len(pivot)} utterances, {speakers} speakers",
           ylabel="STOI (digital input-side)", ylim=(0, 1.05))
    ax.set_xticks(range(5), labels)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(output / "paired_stoi.png", dpi=200)


if __name__ == "__main__":
    main()
