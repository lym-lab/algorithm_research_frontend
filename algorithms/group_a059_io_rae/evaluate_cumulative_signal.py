"""Measure the finite-window boundary term in the paper's cumulative-signal response."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SAMPLE_RATE = 16000
FREQUENCIES = (100, 1000, 4000)
WINDOWS = (1600, 4096, 16000)


def _signals(length):
    time = np.arange(length) / SAMPLE_RATE
    frequency_grid = SAMPLE_RATE / length
    exact_tones = sum(np.cos(2 * np.pi * round(f / frequency_grid) * frequency_grid * time)
                      for f in FREQUENCIES)
    offset_tones = sum(np.cos(2 * np.pi * (f + 1.5) * time + 0.23) for f in FREQUENCIES)
    return {"integer_periods": exact_tones, "noninteger_periods": offset_tones,
            "with_dc_offset": exact_tones + 0.1, "noninteger_periods_centered": offset_tones - offset_tones.mean()}


def _measure(label, signal):
    delta = np.fft.rfft(signal)[1:]
    cumulative = np.fft.rfft(np.cumsum(signal))[1:]
    bins = np.arange(1, len(delta) + 1)
    difference_response = 1 - np.exp(-2j * np.pi * bins / signal.size)
    approximate = delta / difference_response
    # The DFT uses circular first differences. The first sample carries the wraparound jump.
    finite_window = (delta - np.sum(signal)) / difference_response
    norm = np.linalg.norm(cumulative)
    approximation_error = float(np.linalg.norm(approximate - cumulative) / norm)
    finite_error = float(np.linalg.norm(finite_window - cumulative) / norm)
    assert finite_error < 1e-10
    return {"signal": label, "samples": signal.size, "rate_hz": SAMPLE_RATE, "sample_mean": float(signal.mean()),
            "paper_approx_relative_l2": approximation_error, "finite_identity_relative_l2": finite_error}


def evaluate(output):
    rows = [_measure(label, signal) for length in WINDOWS for label, signal in _signals(length).items()]
    summary = {"cases": len(rows), "excluded_dc_bin": True,
               "finite_window_max_relative_l2": max(r["finite_identity_relative_l2"] for r in rows),
               "paper_approx_max_relative_l2": {label: max(r["paper_approx_relative_l2"] for r in rows
                                                          if r["signal"] == label)
                                                for label in _signals(WINDOWS[0])}}
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation" / "cumulative_boundary")
    evaluate(parser.parse_args().output)
