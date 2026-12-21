"""Draw waveform, spectrum and payload bits from actual PCM16 WAV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from scipy.signal import welch

from watermark import WatermarkPipeline
from watermark.baseline import DEFAULT_STRENGTH, SAMPLE_RATE, _read_wav


def draw_comparison(original_path, marked_path, expected, output, *, strength=DEFAULT_STRENGTH):
    if not re.fullmatch(r"(?:[01]{8}|[01]{32})", expected):
        raise ValueError("expected 须为 8 或 32 位二进制字符串。")
    original, marked = _read_wav(original_path), _read_wav(marked_path)
    if len(original) != len(marked):
        raise ValueError("波形与频谱对比需要等长、已对齐的原始 WAV 和水印 WAV。")
    result = WatermarkPipeline(strength=strength).extract(marked_path, len(expected))
    candidate = result["candidate_bits"]
    decoded = result["watermark"]
    matched = [a == b for a, b in zip(expected, decoded, strict=True)]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, (waveform, spectrum, bits) = plt.subplots(
        3, 1, figsize=(12, 8), layout="constrained", gridspec_kw={"height_ratios": [2, 2, 1]},
    )
    try:
        time = np.arange(len(original)) / SAMPLE_RATE
        waveform.plot(time, original, label="Original", lw=0.65, color="#174466")
        waveform.plot(time, marked, label="Watermarked", lw=0.5, alpha=0.75, color="#d46330")
        waveform.set(xlabel="Time (s)", ylabel="Amplitude", title="PCM16 waveform")
        nperseg = min(2048, len(original))
        for data, label, color in ((original, "Original", "#174466"), (marked, "Watermarked", "#d46330")):
            freq, power = welch(data, SAMPLE_RATE, nperseg=nperseg)
            spectrum.plot(freq, 10 * np.log10(np.maximum(power, 1e-14)), label=label, lw=1, color=color)
        spectrum.set(xlabel="Frequency (Hz)", ylabel="PSD (dB/Hz)", title="Welch power spectral density")
        for axis in (waveform, spectrum):
            axis.legend(loc="upper right")
            axis.grid(True, alpha=0.2)

        bits.imshow(
            [[0] * len(expected), [1 if match else 2 for match in matched]],
            cmap=ListedColormap(["#e4ecf3", "#c4e4d7", "#ffc6ba"]), vmin=0, vmax=2,
            aspect="auto", interpolation="nearest",
        )
        for row, strip in enumerate((expected, decoded)):
            for index, value in enumerate(strip):
                bits.text(index, row, value, ha="center", va="center", fontsize=9, color="#16283d")
        bits.set_yticks([0, 1], ["Expected", "Decoded"])
        bits.set_xticks(range(len(expected)), range(1, len(expected) + 1), fontsize=8)
        validity = "valid" if result["valid"] else "invalid"
        errors = matched.count(False)
        bits.set(title=f"Payload comparison  |  packet {validity}  |  {errors}/{len(expected)} bit errors",
                 xlabel="Bit position")
        fig.suptitle(f"A046 DCT-QIM  |  {Path(original_path).stem}  |  step {strength:g}")
        fig.savefig(output, dpi=160)
    finally:
        plt.close(fig)

    with output.with_suffix(".bits.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("bit_index", "expected", "decoded", "candidate", "match", "packet_valid"))
        for index, (a, b, raw, match) in enumerate(zip(expected, decoded, candidate, matched, strict=True), 1):
            writer.writerow((index, a, b, raw, int(match), int(result["valid"])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("watermarked", type=Path)
    parser.add_argument("expected")
    parser.add_argument("--strength", type=float, default=DEFAULT_STRENGTH)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = draw_comparison(args.original, args.watermarked, args.expected, args.output, strength=args.strength)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(f"packet_valid={result['valid']}; candidate_bits={result['candidate_bits']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
