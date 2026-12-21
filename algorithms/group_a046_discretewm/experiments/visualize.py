"""Make capacity plots and replay real success/failure cases from the trial records."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scipy.signal import stft, welch

from watermark import WatermarkPipeline
from watermark.baseline import SAMPLE_RATE, _read_wav, _write_wav
from .attacks import apply, plan


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def overview(paper, capacity, output):
    groups = defaultdict(list)
    for row in paper:
        if row["condition"] == "clean":
            groups[row["official_subset"], int(row["bits"])].append(row)
    x, labels = np.arange(2), ["test-clean", "test-other"]
    colors = {8: "#236d7c", 16: "#87939d", 32: "#c05832"}
    fig, (subsets, lengths) = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for offset, bits in ((-.18, 8), (.18, 32)):
        counts = [sum(row["complete_recovery"] == "1" for row in groups[label,bits]) for label in labels]
        total = [len(groups[label,bits]) for label in labels]
        bars = subsets.bar(x+offset, [p/t*100 for p,t in zip(counts,total)], .32, label=f"{bits} bits", color=colors[bits])
        subsets.bar_label(bars, labels=[f"{a}/{b}" for a,b in zip(counts,total)], padding=4, fontsize=9)
    subsets.set_xticks(x, labels)
    subsets.set(xlabel="Official subset", ylabel="Complete recovery (%)", ylim=(0, 100), title="One-second clean trials")
    subsets.legend(frameon=False)
    by_length = defaultdict(list)
    for row in capacity:
        if row["condition"] == "clean" and row["payload_kind"] == "random" and row["duration_s"]:
            by_length[row["length_request_s"], int(row["bits"])].append(row)
    lengths_list = ["0.5", "1", "2", "4", "8", "full"]
    for bits in (8, 32):
        curve = [
            100 * sum(row["complete_recovery"] == "1" for row in by_length[label,bits]) / len(by_length[label,bits])
            if by_length[label,bits] else np.nan for label in lengths_list
        ]
        lengths.plot(lengths_list, curve, color=colors[bits], marker="o", label=f"{bits} bits")
    lengths.set(xlabel="Clip length (s)", ylabel="Complete recovery (%)", ylim=(0, 104),
                title="Capacity test on eligible durations")
    lengths.legend(frameon=False)
    for axis in (subsets, lengths):
        axis.grid(axis="y", alpha=.20)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("A046 fixed DCT-QIM baseline  |  Step 0.28", fontsize=14, fontweight="semibold")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def replay(rows, data_root, output):
    def key(row):
        return tuple(row[k] for k in ("sample", "bits", "trial", "official_subset"))

    clean_by_key = {key(row): row for row in rows if row["condition"] == "clean" and row["status"] == "ok"}
    failure = next(row for row in rows
                   if row["condition"] == "crop100ms" and row["status"] == "payload_failed"
                   and row["bits"] == "32" and key(row) in clean_by_key)
    cleaned = clean_by_key[key(failure)]
    source = data_root / cleaned["official_subset"] / cleaned["source_path"]
    sample_start = int(cleaned["crop_start_sample"])
    original = _read_wav(source)[sample_start:sample_start + int(cleaned["input_samples"])]
    source_wave, marked, attacked = (output / p for p in ("example_original.wav", "example_marked.wav", "example_crop.wav"))
    _write_wav(source_wave, original)
    pipeline = WatermarkPipeline(strength=float(cleaned["strength"]))
    pipeline.embed(source_wave, marked, cleaned["expected_bits"], seed=int(cleaned["selection_seed"]))
    actual_path, metadata = apply(plan("crop100ms", int(failure["attack_seed"])), marked, attacked)
    outcomes = [pipeline.extract(path, 32, seed=int(cleaned["selection_seed"])) for path in (marked, actual_path)]
    assert outcomes[0]["watermark"] == cleaned["decoded_bits"]
    assert outcomes[1]["watermark"] == failure["decoded_bits"]
    report = {"matched_rows": [cleaned, failure], "replay_attack": metadata}
    (output / "example_rows.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return original, _read_wav(marked), outcomes, cleaned


def plot_case(original, marked, outcomes, row, output):
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
    axes = axes.ravel()
    time = np.arange(len(marked)) / SAMPLE_RATE
    axes[0].plot(time, original, lw=.65, color="#214a75", label="Original")
    axes[0].plot(time, marked, lw=.55, alpha=.6, color="#c05832", label="Marked")
    axes[0].set(title="PCM16 time signals", xlabel="Time (s)", ylabel="Amplitude")
    axes[0].legend(frameon=False)
    axes[1].plot(time, marked-original, lw=.6, color="#9d3e53")
    axes[1].set(title="Marked minus original", xlabel="Time (s)", ylabel="Amplitude")
    for signal, label, color in ((original, "Original", "#214a75"), (marked, "Marked", "#c05832")):
        hz, psd = welch(signal, fs=SAMPLE_RATE, nperseg=2048)
        axes[4].plot(hz, 10 * np.log10(np.maximum(psd, 1e-14)), label=label, lw=.8, color=color)
    axes[4].set(title="Welch power spectral density", xlabel="Frequency (Hz)", ylabel="dB/Hz")
    axes[4].legend(frameon=False)
    _, _, original_stft = stft(original, fs=SAMPLE_RATE, nperseg=400, noverlap=320)
    peak = 20*np.log10(max(np.max(np.abs(original_stft)), 1e-9))
    for axis, audio, label in ((axes[2], original, "Original STFT"), (axes[3], marked, "Marked STFT")):
        hz, times, spec = stft(audio, fs=SAMPLE_RATE, nperseg=400, noverlap=320, window="hann")
        image = axis.pcolormesh(times, hz, 20*np.log10(np.maximum(np.abs(spec), 1e-9)),
                                shading="auto", cmap="magma", vmin=peak-70, vmax=peak)
        axis.set(title=label, xlabel="Time (s)", ylabel="Frequency (Hz)", ylim=(0, 8000))
    fig.colorbar(image, ax=[axes[2], axes[3]], shrink=.77, label="Magnitude (dB)")
    expected = row["expected_bits"]
    sequences = [expected, outcomes[0]["watermark"], outcomes[1]["watermark"]]
    status = [[0]*32] + [[1 if a==b else 3 if b=="?" else 2 for a,b in zip(expected, seq)] for seq in sequences[1:]]
    axes[5].imshow(status, cmap=ListedColormap(["#ecf1f4", "#b1d7c7", "#f9b6a9", "#f1d69e"]),
                   aspect="auto", vmin=0, vmax=3)
    for y, seq in enumerate(sequences):
        for x, bit in enumerate(seq):
            axes[5].text(x, y, bit, va="center", ha="center", fontsize=6.6, color="#182f39")
    axes[5].set_yticks(range(3), ["Expected", "Clean", "Crop 100 ms"])
    axes[5].set_xticks(range(0,32,3), range(1,33,3))
    axes[5].set(title=f"Payload  |  Clean valid {outcomes[0]['valid']}  |  Crop valid {outcomes[1]['valid']}",
                xlabel="Bit position")
    fig.suptitle(f"A046 audio evidence  |  {row['sample']}", fontsize=14, fontweight="semibold")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    overview(read(args.results/"paper_protocol.csv"), read(args.results/"capacity_test.csv"),
             args.out/"capacity_overview.png")
    original, marked, outcomes, row = replay(read(args.results/"long_protocol.csv"), args.data, args.out)
    plot_case(original, marked, outcomes, row, args.out/"waveform_spectrum_bits.png")
    print("Charts generated from experiment CSV; clean and crop WAV outcomes independently replayed.")


if __name__ == "__main__":
    main()
