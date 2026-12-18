"""Render two experiment figures from the held-out waveforms and raw ASR results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft

from evaluate_audio_quality import floats, read_locations, variants
from evaluate_heldout import samples
from evaluate_paper_components import EVALUATION


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _representative_case(asr_rows, quality_rows):
    recognizers = {row["recognizer"] for row in asr_rows}
    by_case = {}
    for row in asr_rows:
        if row["condition"] == "clean" and row["full_phrase_hit"] == "True":
            by_case.setdefault(row["id"], set()).add(row["recognizer"])
    scores = {row["id"]: float(row["stoi"]) for row in quality_rows
              if row["condition"] == "mute" and by_case.get(row["id"]) == recognizers}
    center = median(scores.values())
    return min(scores, key=lambda case_id: (abs(scores[case_id] - center), case_id))


def _waveforms(wav, case, location, output):
    processed = variants(wav, location)
    start, end = float(location["start_s"]), float(location["end_s"])
    signals = {"Original": floats(wav), "MFA interval muted": floats(processed["mute"]),
               "Byte-exact recovery": floats(processed["restored"])}
    first = max(0, int((start - 0.45) * 16000))
    last = min(len(signals["Original"]), int((end + 0.45) * 16000))
    timeline = np.arange(first, last) / 16000
    amplitude = max(0.02, np.max(np.abs(signals["Original"][first:last])))
    fig, axes = plt.subplots(3, 2, figsize=(11, 7), sharex=True, layout="constrained")
    colours = ("#285a8a", "#b84b2c", "#167d70")
    for index, ((label, samples_pcm), colour) in enumerate(zip(signals.items(), colours, strict=True)):
        window = samples_pcm[first:last]
        wave_axis, spec_axis = axes[index]
        wave_axis.plot(timeline, window, color=colour, linewidth=0.65)
        wave_axis.set_ylim(-amplitude * 1.06, amplitude * 1.06)
        wave_axis.set_ylabel(label)
        hz, times, spectrum = stft(window, fs=16000, nperseg=320, noverlap=240, boundary=None, padded=False)
        dB = 20 * np.log10(np.maximum(1e-7, np.abs(spectrum)))
        mesh = spec_axis.pcolormesh(times + first / 16000, hz / 1000, dB, shading="auto", cmap="magma",
                                  vmin=-80, vmax=-25)
        spec_axis.set_ylim(0, 5)
        spec_axis.set_ylabel("kHz")
        for axis in (wave_axis, spec_axis):
            axis.axvline(start, color="#a6561f", linestyle="--", linewidth=1.1)
            axis.axvline(end, color="#a6561f", linestyle="--", linewidth=1.1)
            axis.set_xlim(timeline[0], timeline[-1])
        wave_axis.axvspan(start, end, alpha=0.07, color="#ab521d")
    axes[0, 0].set_title("Waveform")
    axes[0, 1].set_title("Short-time spectrum")
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.colorbar(mesh, ax=axes[:, 1], label="dBFS", shrink=0.82)
    fig.suptitle(f"{case['id']}  |  Target: {case['phrase']}  |  MFA: {start:.2f}–{end:.2f} s", fontsize=15)
    fig.savefig(output / "local_recovery_case.png", dpi=170)
    plt.close(fig)


def _padding_figure(rows, output):
    groups = {}
    for row in rows:
        if row["condition"] not in ("mute", "mute_pad_100ms"):
            continue
        groups.setdefault((row["recognizer"], row["id"]), {})[row["condition"]] = int(row["public_edits"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    worst = {}
    for axis, recognizer, label in zip(axes, ("whisper", "vosk"), ("Whisper tiny.en", "Vosk small en-us"), strict=True):
        values = [(case_id, data["mute_pad_100ms"] - data["mute"])
                  for (model, case_id), data in groups.items() if model == recognizer]
        values.sort(key=lambda row: row[1])
        changes = np.asarray([value for _, value in values])
        axis.scatter(range(1, len(values) + 1), changes, c=np.where(changes > 0, "#b84b2c", "#167d70"), s=32)
        axis.axhline(0, linewidth=0.8, color="#455464")
        axis.set_yscale("symlog", linthresh=4)
        axis.set_title(label)
        axis.set_xlabel("Utterances ordered by error change")
        axis.grid(axis="y", alpha=0.24)
        worst[recognizer] = {"id": values[-1][0], "additional_edits": values[-1][1]}
        offset = (-8, -16) if values[-1][1] > 30 else (-5, 7)
        axis.annotate(f"+{values[-1][1]}", (len(values), values[-1][1]), xytext=offset,
                      textcoords="offset points", ha="right", color="#822d1b")
    axes[0].set_ylabel("Additional public-word errors per utterance")
    axes[0].set_yticks([-4, -2, 0, 2, 4, 10, 30, 100])
    axes[0].set_yticklabels(["−4", "−2", "0", "+2", "+4", "+10", "+30", "+100"])
    fig.suptitle("Effect of extending the MFA mute interval by 100 ms on each side", fontsize=14)
    fig.savefig(output / "local_padding_case.png", dpi=170)
    plt.close(fig)
    return worst


def render(manifest, heldout, quality, output):
    asr_rows = _read_csv(heldout / "cases.csv")
    locations = read_locations(heldout / "locations.csv")
    chosen = _representative_case(asr_rows, _read_csv(quality / "cases.csv"))
    _, case, wav = next(item for item in samples(manifest) if item[1]["id"] == chosen)
    output.mkdir(parents=True, exist_ok=True)
    _waveforms(wav, case, locations[chosen], output)
    worst = _padding_figure(asr_rows, output)
    result = {"recovery_case": chosen,
              "recovery_case_selection": "closest to median mute STOI among cases with clean detections by both models",
              "target_phrase": case["phrase"], "mfa_interval": locations[chosen],
              "largest_added_errors_after_padding": worst,
              "largest_padding_case_transcripts": [row for row in asr_rows
                  if row["id"] == worst[row["recognizer"]]["id"] and row["condition"] in ("mute", "mute_pad_100ms")]}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(chosen, json.dumps(worst))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=EVALUATION / "heldout" / "manifest.json")
    parser.add_argument("--heldout", type=Path, default=EVALUATION / "heldout_results")
    parser.add_argument("--quality", type=Path, default=EVALUATION / "audio_quality")
    parser.add_argument("--output", type=Path, default=EVALUATION / "case_figures")
    args = parser.parse_args()
    render(args.manifest, args.heldout, args.quality, args.output)
