"""Plot coverage and residual matches from the paired privacy audit."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(root):
    audit = json.loads((root / "automatic_privacy/summary.json").read_text(encoding="utf-8"))
    keywords = json.loads((root / "keyword_inputs/summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    colors = ("#276098", "#b95324")
    sources = ("reference", "whisper", "vosk")
    for index, field in enumerate(("present", "top5")):
        values = [keywords["sources"][source][field] for source in sources]
        bars = axes[0].bar(np.arange(3) + (index - 0.5) * 0.36, values, width=0.35, color=colors[index],
                           label=("In transcript", "In top five")[index])
        axes[0].bar_label(bars, padding=2)
    axes[0].set_xticks(range(3), ("Reference", "Whisper", "Vosk"))
    axes[0].set(title="Preselected phrase coverage", ylabel="Utterances", ylim=(0, audit["attempted"] + 6))
    paired = audit["both_located"]
    for model_index, model in enumerate(("whisper", "vosk")):
        groups = [audit["totals"][f"paired/{model}/{name}"] for name in ("mute", "auto_0", "auto_40", "auto_80")]
        for axis, field in zip(axes[1:], ("unique_word", "public_edits"), strict=True):
            values = [group[field] for group in groups]
            if field == "public_edits":
                values = [100 * group[field] / group["public_words"] for group in groups]
            bars = axis.bar(np.arange(4) + (model_index - 0.5) * 0.36, values, width=0.35,
                            color=colors[model_index], label=model.capitalize())
            axis.bar_label(bars, fmt="%.1f" if field == "public_edits" else "%d", padding=2, fontsize=9)
            axis.set_xticks(range(4), ("MFA", "0 ms", "40 ms", "80 ms"))
            axis.set_xlabel("Reference alignment   /   Automatic padding per side", fontsize=9)
    axes[1].set(title="Target token absent from public text", ylabel="Utterances with a match")
    axes[2].set(title="Word error against public text", ylabel="Word error rate (%)")
    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.23)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2, frameon=False)
        axis.margins(y=0.22)
    fig.suptitle(f"LibriSpeech   |   {audit['attempted']} utterances screened   ·   {paired} with both phrases located for paired evaluation")
    fig.savefig(root / "case_figures/automatic_privacy.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    render(Path(__file__).resolve().parent / "evaluation")
