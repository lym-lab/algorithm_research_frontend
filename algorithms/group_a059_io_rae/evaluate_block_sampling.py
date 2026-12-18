"""Measure block averaging and accumulation on fixed mathematical test signals."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
RATE = 16000
FRAMES = 24000
BLOCK_SIZES = (1, 2, 3, 4, 5)
HIGH_START_HZ = 2000


def _signals():
    time = np.arange(FRAMES) / RATE
    return {"low_tone_200hz": np.cos(2 * np.pi * 200 * time),
            "high_tone_4000hz": np.cos(2 * np.pi * 4000 * time),
            "mixed_tones": sum(np.cos(2 * np.pi * frequency * time) for frequency in (200, 1000, 3600, 6000)),
            "alternating_pcm": 1 - 2 * (np.arange(FRAMES) % 2)}


def _high_fraction(signal):
    spectrum = np.fft.rfft(signal - signal.mean())
    powers = np.abs(spectrum) ** 2
    powers[1:-1] *= 2  # One-sided energy, with DC and Nyquist counted once.
    total = powers.sum()
    if total <= np.finfo(float).eps * signal.size ** 2:
        return None
    hz = np.fft.rfftfreq(signal.size, 1 / RATE)
    return float(powers[hz >= HIGH_START_HZ].sum() / total)


def _measure(label, signal, size):
    blocks = signal.reshape(-1, size)
    sampled = blocks.mean(axis=1)
    reshaped = np.repeat(sampled, size)
    error = signal - reshaped
    distortion = float(np.linalg.norm(error) / np.linalg.norm(signal))
    retained_energy = float(np.dot(reshaped, reshaped) / np.dot(signal, signal))
    assert np.isclose(distortion ** 2 + retained_energy, 1, atol=1e-12)
    cumulative = np.cumsum(reshaped - reshaped.mean(), dtype=np.float64)
    return {"fixed_signal": label, "block_size": size, "count_before": signal.size, "count_after": sampled.size,
            "relative_l2_after_block_repeat": distortion, "fraction_energy_retained": retained_energy,
            "input_high_band_energy_fraction": _high_fraction(signal),
            "repeated_high_band_energy_fraction": _high_fraction(reshaped),
            "accumulated_high_band_energy_fraction": _high_fraction(cumulative)}


def _checks():
    blocks = np.array([-3, 0, 2, 5])
    for size in BLOCK_SIZES:
        source = np.repeat(blocks, size)
        assert np.array_equal(np.repeat(source.reshape(-1, size).mean(axis=1), size), source)
    alternating = _measure("alternating", np.tile([1, -1], 20), 2)
    assert alternating["fraction_energy_retained"] == 0 and alternating["relative_l2_after_block_repeat"] == 1
    assert alternating["input_high_band_energy_fraction"] == 1
    return {"block_constant_round_trip": True, "s2_alternating_signal_cancels": True,
            "orthogonal_error_energy_identity": True}


def evaluate(output):
    checks = _checks()
    rows = [_measure(label, signal, size) for label, signal in _signals().items() for size in BLOCK_SIZES]
    summary = {"cases": len(rows), "sample_rate_hz": RATE, "frames": FRAMES, "high_band_start_hz": HIGH_START_HZ,
               "grouping_interpretation": "half-open blocks with exactly s samples; synthetic signal only",
               "checks": checks, "mixed_tone_s2": next(row for row in rows if row["fixed_signal"] == "mixed_tones"
                                                         and row["block_size"] == 2)}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation" / "block_sampling")
    evaluate(parser.parse_args().output)
