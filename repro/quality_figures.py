"""Score ViSQOL and reproduce the plots backed by saved objective measurements."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import stft

from distortions import resample
from report import METHODS, QUALITY_METHODS, read_database, write_csv


def read_audio(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    return resample(audio.mean(axis=1), rate, 16000)


def score_visqol(pair):
    from visqol import VisqolApi

    name, clean, marked = pair
    ref, deg = read_audio(clean), read_audio(marked)
    length = min(len(ref), len(deg))
    visqol = VisqolApi()
    visqol.create(mode="speech", use_lattice_model=True)
    score = visqol.measure_from_arrays(ref[:length], deg[:length], 16000).moslqo
    return name, float(score)


def paths_for_sample(row, audio_dir):
    return Path(row["path"]), audio_dir / (row["id"].replace("/", "__") + ".wav")


def visqol_for_method(rows, audio_dir, target, workers):
    pairs = [(row["id"], *paths_for_sample(row, audio_dir)) for row in rows]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        outputs = list(executor.map(score_visqol, pairs, chunksize=8))
    target.parent.mkdir(parents=True, exist_ok=True)
    write_csv(target, ["sample", "visqol"], outputs)
    print(f"ViSQOL {audio_dir.name}: {len(outputs)} scores", flush=True)


def visqol_interval(rows, path, seed):
    if not path.exists():
        return None
    with path.open(encoding="utf8", newline="") as handle:
        scores = {r["sample"]: float(r["visqol"]) for r in csv.DictReader(handle)}
    if set(scores) != {row["id"] for row in rows}:
        return None
    rng = np.random.default_rng(seed)
    draws = np.zeros(10000)
    for corpus in sorted({row["corpus"] for row in rows}):
        values = np.array([scores[row["id"]] for row in rows if row["corpus"] == corpus])
        draws += rng.choice(values, (len(draws), len(values)), replace=True).sum(axis=1)
    lower, upper = np.quantile(draws / len(rows), [0.025, 0.975])
    return float(np.mean(list(scores.values()))), float(lower), float(upper)


def figures(rows, full, out, protocol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = len(rows)
    names = [name for name in METHODS if name != "Ours"]
    conditions = ["Identity", *protocol["reconstruction"]]
    colors = ["#bcbcbc", "#477da7", "#6e9e70", "#91728d", "#ad7953", "#668593", "#ba6a67"]
    fig, axes = plt.subplots(1, len(names), figsize=(15, 3.8), sharey=True)
    fig.subplots_adjust(left=.055, right=.99, bottom=.18, top=.82, wspace=.10)
    for axis, name in zip(axes, names, strict=True):
        stats, _ = read_database(full / f"{METHODS[name]}.sqlite")
        acc = [stats[key][1] if key in stats and stats[key][0] == count else np.nan for key in conditions]
        bars = axis.bar(np.arange(len(conditions)), acc, color=colors, width=.83, zorder=2)
        axis.bar_label(bars, [f"{x:.2f}" if np.isfinite(x) else "" for x in acc], padding=2, fontsize=8)
        axis.set_ylim(0, 1.12)
        axis.set_xticks([])
        axis.set_xlabel(name, fontweight="bold")
        axis.grid(axis="y", alpha=.23)
    axes[0].set_ylabel("Bit accuracy")
    fig.legend(bars, conditions, loc="upper center", ncol=len(conditions), frameon=False)
    fig.savefig(out / "Figure_1.png", dpi=180)
    plt.close(fig)

    mos = [visqol_interval(rows, full / "mos" / METHODS[name] / "visqol.csv", protocol["seed"])
           for name in QUALITY_METHODS]
    if any(value is not None for value in mos):
        fig, axis = plt.subplots(figsize=(8, 4.2), layout="constrained")
        for i, (name, interval) in enumerate(zip(QUALITY_METHODS, mos, strict=True)):
            if interval is None:
                continue
            mean, lo, hi = interval
            axis.barh(i, mean, color=colors[i + 1], height=.62)
            axis.errorbar(mean, i, xerr=[[mean-lo], [hi-mean]], color="#202020", capsize=3)
            axis.text(hi + .07, i, f"{mean:.2f}", va="center")
        axis.set_yticks(range(len(QUALITY_METHODS)), QUALITY_METHODS)
        axis.set_xlim(0, 5)
        axis.set_xlabel("ViSQOL MOS-LQO, speech mode (95% bootstrap CI)")
        axis.invert_yaxis()
        fig.savefig(out / "Figure_4.png", dpi=180)
        plt.close(fig)
        write_csv(out / "Figure_4_intervals.csv", ["Method", "Mean", "95% CI lower", "95% CI upper"],
                  [[name, *interval] for name, interval in zip(QUALITY_METHODS, mos) if interval is not None])

    sample = next(
        (row for row in rows
         if all(paths_for_sample(row, full / "audio" / key)[1].is_file() for key in METHODS.values())),
        rows[len(rows) // 2],
    )
    clean = read_audio(Path(sample["path"]))
    signals = {"Original": clean}
    for name, key in METHODS.items():
        marked = paths_for_sample(sample, full / "audio" / key)[1]
        if marked.is_file():
            audio = read_audio(marked)
            length = min(len(audio), len(clean))
            signals[name] = audio[:length] - clean[:length]
    fig = plt.figure(figsize=(13, 5.7), layout="constrained")
    grid = fig.add_gridspec(4, 4)
    axes = [fig.add_subplot(grid[1:3, 0])]
    axes.extend(fig.add_subplot(grid[start:start+2, col], sharex=axes[0], sharey=axes[0])
                for start in (0, 2) for col in (1, 2, 3))
    reference = max(np.abs(stft(clean, fs=16000, nperseg=512, noverlap=384)[2]).max(), 1e-10)
    for axis, name in zip(axes, ["Original", *METHODS], strict=True):
        if name not in signals:
            axis.set_axis_off()
            continue
        freq, time, spec = stft(signals[name], fs=16000, nperseg=512, noverlap=384)
        spec = np.abs(spec)
        level = 20 * np.log10(np.maximum(spec / reference, 1e-7))
        image = axis.pcolormesh(time, freq / 1000, level, vmin=-70, vmax=0, cmap="viridis", shading="auto")
        axis.set_title(name)
        axis.set_ylim(0, 8)
    fig.colorbar(image, ax=axes, label="dB relative to original peak", shrink=.78)
    fig.supxlabel("Time (s)")
    fig.supylabel("Frequency (kHz)")
    fig.suptitle(f"Waveform difference spectrograms for {sample['id']}")
    fig.savefig(out / "Figure_5.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", nargs="+", required=True, type=Path)
    parser.add_argument("--full", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("protocol.json"))
    parser.add_argument("--key", choices=METHODS.values())
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    rows = sorted((row for manifest in args.manifest for row in json.loads(manifest.read_text())),
                  key=lambda row: row["id"])
    if args.key:
        visqol_for_method(rows, args.full / "audio" / args.key,
                          args.full / "mos" / args.key / "visqol.csv", args.workers)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        figures(rows, args.full, args.out, json.loads(args.protocol.read_text()))


if __name__ == "__main__":
    main()
