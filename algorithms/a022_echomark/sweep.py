"""Controlled EchoMark delay sweep with repeated random seeds.

The paper evaluates five echo-delay profiles.  This script spans the reported
25--800 ms range, repeats every profile with several seeds, and writes trial
and aggregate tables plus a dependency-free SVG chart.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from echomark import apply_echomark
from experiment import mono, objective_metrics, write_wav


def parse_numbers(value: str, cast) -> list:
    values = [cast(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("at least one value is required")
    return values


def mean_std(rows: list[dict], key: str) -> tuple[float, float]:
    values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
    return round(float(values.mean()), 5), round(float(values.std(ddof=0)), 5)


def write_svg(path: Path, summary: list[dict]) -> None:
    width, height = 1100, 620
    left, top, chart_w, chart_h = 90, 70, 920, 420
    stoi_values = [float(row["stoi_mean"]) for row in summary]
    points = []
    for index, value in enumerate(stoi_values):
        x = left + (index / max(1, len(summary) - 1)) * chart_w
        y = top + (1.0 - value) * chart_h
        points.append((x, y))
    polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    labels = []
    for (x, y), row in zip(points, summary):
        labels.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="#ff9d00"/>'
            f'<text x="{x:.1f}" y="{y - 16:.1f}" text-anchor="middle" '
            f'font-size="20">{float(row["stoi_mean"]):.3f}</text>'
            f'<text x="{x:.1f}" y="{top + chart_h + 38:.1f}" text-anchor="middle" '
            f'font-size="20">{row["base_delay_ms"]} ms</text>'
        )
    grid = []
    for tick in range(0, 11, 2):
        value = tick / 10
        y = top + (1.0 - value) * chart_h
        grid.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + chart_w}" y2="{y:.1f}" '
            f'stroke="#d9e2ef" stroke-width="1"/>'
            f'<text x="{left - 18}" y="{y + 7:.1f}" text-anchor="end" font-size="18">{value:.1f}</text>'
        )
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/>
<text x="{width / 2}" y="36" text-anchor="middle" font-size="28" font-weight="700">EchoMark delay sweep: STOI mean across seeds</text>
{''.join(grid)}
<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" stroke="#17365d" stroke-width="2"/>
<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" stroke="#17365d" stroke-width="2"/>
<polyline points="{polyline}" fill="none" stroke="#0b5cad" stroke-width="5"/>
{''.join(labels)}
<text x="28" y="{top + chart_h / 2}" text-anchor="middle" font-size="22" transform="rotate(-90 28 {top + chart_h / 2})">STOI</text>
<text x="{width / 2}" y="{height - 32}" text-anchor="middle" font-size="18">Lower values indicate stronger input-side intelligibility degradation; cloning efficacy still requires TTS outputs.</text>
</svg>'''
    path.write_text(svg, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a repeated five-profile EchoMark delay sweep.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--delays", default="25,50,100,200,800")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--alpha", type=float, default=1.2)
    parser.add_argument("--noise-variance", type=float, default=0.0005)
    args = parser.parse_args()

    delays = parse_numbers(args.delays, float)
    seeds = parse_numbers(args.seeds, int)
    sample_rate, raw = wavfile.read(args.input)
    clean = mono(raw)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    trials: list[dict] = []
    for delay in delays:
        for seed in seeds:
            protected, report = apply_echomark(
                clean,
                sample_rate,
                base_delay_ms=delay,
                alpha=args.alpha,
                noise_variance=args.noise_variance,
                seed=seed,
            )
            metrics = objective_metrics(clean, protected, sample_rate)
            row = {
                "base_delay_ms": delay,
                "seed": seed,
                "alpha": args.alpha,
                "noise_variance": args.noise_variance,
                "realized_delays_ms": "/".join(map(str, report["realized_delays_ms"])),
                **metrics,
            }
            trials.append(row)
            if seed == seeds[0]:
                write_wav(args.output_dir / f"delay_{delay:g}ms.wav", sample_rate, protected)

    summary: list[dict] = []
    for delay in delays:
        group = [row for row in trials if row["base_delay_ms"] == delay]
        record: dict[str, float | int] = {"base_delay_ms": delay, "repeats": len(group)}
        for key in ("snrseg_db", "stoi", "pesq_wb", "correlation"):
            mean, std = mean_std(group, key)
            record[f"{key}_mean"] = mean
            record[f"{key}_std"] = std
        summary.append(record)

    for name, rows in (("trials.csv", trials), ("summary.csv", summary)):
        with (args.output_dir / name).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    payload = {
        "input": str(args.input),
        "sample_rate_hz": sample_rate,
        "delays_ms": delays,
        "seeds": seeds,
        "alpha": args.alpha,
        "noise_variance": args.noise_variance,
        "trials": trials,
        "summary": summary,
        "scope": "Repeated digital input-side evaluation; physical re-recording and voice-cloning outputs remain required.",
    }
    (args.output_dir / "sweep.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_svg(args.output_dir / "stoi_delay_sweep.svg", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
