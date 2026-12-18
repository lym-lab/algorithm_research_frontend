"""Plot the original, published and local-control signals on aligned time axes."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft

from evaluate_author_samples import DATA, load_cases
from evaluate_audio_quality import floats


def render(folder, output):
    with (DATA / "results/quality.csv").open(encoding="utf-8-sig", newline="") as stream:
        quality = {int(row["id"]): row for row in csv.DictReader(stream) if row["condition"] == "recovered"}
    controls = json.loads((DATA / "local_control/summary.json").read_text(encoding="utf-8"))["controls"]
    fig, axes = plt.subplots(4, 3, figsize=(13, 8), sharex="col", layout="constrained")
    for column, (case, clips) in enumerate(load_cases(folder)):
        reference = floats(clips["clean"])
        interval = controls[column]
        a, b = interval["start_frame"] / 16000, interval["end_frame"] / 16000
        axes[0, column].set_title(case["old"] + " → " + case["new"], fontsize=14)
        for index, condition in enumerate(("clean", "protected", "recovered")):
            signal = floats(clips[condition])
            hz, times, spec = stft(signal, fs=16000, nperseg=400, noverlap=320, nfft=512)
            axis = axes[index, column]
            mesh = axis.pcolormesh(times, hz / 1000, 20 * np.log10(np.maximum(abs(spec), 1e-8)),
                                   vmin=-85, vmax=-20, cmap="magma", shading="auto")
            axis.set_yticks([0, 2, 4, 6, 8])
            for boundary in (a, b):
                axis.axvline(boundary, color="#5ee9ff", ls="--", lw=1)
        axis = axes[3, column]
        error = np.rint((floats(clips["recovered"]) - reference) * 32768)
        row = quality[case["id"]]
        assert np.max(np.abs(error)) == int(row["max_pcm_error"])
        axis.plot(np.arange(len(error)) / 16000, error, color="#185a82", linewidth=0.55)
        axis.set_xlim(0, len(error) / 16000)
        axis.set_xlabel("Time (s)")
        axis.set_title(f"Peak error {row['max_pcm_error']} counts   ·   SNR {float(row['snr_db']):.2f} dB", fontsize=10)
    for axis, label in zip(axes[:, 0], ("Original (kHz)", "IO-RAE (kHz)", "Recovered (kHz)", "Error (PCM counts)")):
        axis.set_ylabel(label)
    fig.colorbar(mesh, ax=axes[:3, :], label="STFT magnitude (dB)", shrink=0.82)
    fig.suptitle("Author audio triplets   |   Dashed lines mark the local Vosk control interval", fontsize=15)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.audio, args.output)
