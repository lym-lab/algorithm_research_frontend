"""Plot the released inference architecture from the verified author example."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def render(trace, out):
    shape = trace["tensor_shapes"]
    fig, ax = plt.subplots(figsize=(14, 6.15))
    fig.subplots_adjust(left=.025, right=.975, top=.97, bottom=.04)
    ax.set(xlim=(0, 14), ylim=(0, 6))
    ax.axis("off")
    ink = "#203235"

    def box(x, y, w, title, detail, color):
        patch = FancyBboxPatch((x, y), w, .75, boxstyle="round,pad=0.025,rounding_size=0.08",
                               facecolor=color, edgecolor=ink, linewidth=.85)
        ax.add_patch(patch)
        ax.text(x+w/2, y+.49, title, ha="center", va="center", fontsize=10, fontweight="bold", color=ink)
        ax.text(x+w/2, y+.21, detail, ha="center", va="center", fontsize=8, color=ink)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start,
                    arrowprops={"arrowstyle": "-|>", "color": ink, "lw": 1.1, "shrinkA": 1, "shrinkB": 1})

    def wire(points):
        x, y = zip(*points)
        ax.plot(x, y, color=ink, lw=1.05, solid_capstyle="round")

    def dims(name):
        return " × ".join(str(n) for n in shape[name][1:])

    teal, sand, blue, pale = "#d9ebe6", "#f2e6c9", "#dce8f2", "#f2f4f1"
    ax.text(.10, 5.63, "Watermark embedder", size=16, weight="bold", color=ink)
    blocks = [
        (.10, 1.72, "Source speech", "16 kHz mono", pale),
        (2.30, 2.03, "SpeechTokenizer", "Frozen encoder + RVQ", teal),
        (4.84, 2.04, "Watermark adapter", "6 skip-gated blocks", blue),
        (7.36, 1.85, "Codec decoder", "Pseudo-speech", teal),
        (9.73, 2.02, "Spectrogram fusion", "STFT · CNN · iSTFT", sand),
        (12.12, 1.63, "Marked speech", "16 kHz mono", pale),
    ]
    for x, w, title, detail, color in blocks:
        box(x, 4.40, w, title, detail, color)
    for (x, w, *_), (next_x, *_) in zip(blocks, blocks[1:]):
        arrow((x+w+.03, 4.77), (next_x-.03, 4.77))
    wire([(.97, 4.37), (.97, 4.00), (10.74, 4.00)])
    arrow((10.74, 4.00), (10.74, 4.37))
    ax.text(5.8, 3.86, "Original speech is also passed to the fusion network", ha="center", va="top", fontsize=8.5)
    ax.text(5.86, 5.70, "16-bit message", ha="center", va="center", fontsize=10)
    arrow((5.86, 5.53), (5.86, 5.18))
    ax.axhline(3.51, xmin=.005, xmax=.985, color="#c8ceca", lw=.8)
    ax.text(.10, 3.10, "Watermark decoder", size=16, weight="bold", color=ink)
    box(.10, 1.44, 1.72, "Received speech", "Clean or distorted", pale)
    box(2.30, 1.44, 2.03, "Feature encoder", "SEANet · " + dims("decoder_encoder_output"), teal)
    box(5.22, 2.20, 2.25, "Temporal detector", "1D CNN → frame weights", sand)
    box(5.22, .68, 2.25, "Feature pyramid", "6 scales → frame logits", blue)
    box(8.40, 1.44, 2.30, "Weighted mean", dims("hexadecimal_logits") + " logits", sand)
    box(11.61, 1.44, 2.14, "Hexadecimal decode", "4 digits → 16 bits", pale)
    arrow((1.85, 1.82), (2.27, 1.82))
    wire([(4.36, 1.82), (4.76, 1.82), (4.76, 2.575)])
    wire([(4.76, 1.82), (4.76, 1.055)])
    arrow((4.76, 2.575), (5.19, 2.575))
    arrow((4.76, 1.055), (5.19, 1.055))
    wire([(7.50, 2.575), (7.96, 2.575), (7.96, 1.82)])
    wire([(7.50, 1.055), (7.96, 1.055), (7.96, 1.82)])
    arrow((7.96, 1.82), (8.37, 1.82))
    arrow((10.73, 1.82), (11.58, 1.82))
    ax.text(.10, .16, f"Author example: {shape['input'][-1]:,} samples → {shape['temporal_logits'][-1]} frames. "
            f"Decoded bits {trace['decoded_bit_string']}; Hamming distance {trace['bit_errors']}.",
            color=ink, fontsize=9)
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    render(json.loads(args.trace.read_text()), args.out)
