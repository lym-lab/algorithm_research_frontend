from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from n038b.experiments import run_baseline_file, write_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", default="results/attack_smoke.csv")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--grid", help="optional YAML attack grid; otherwise five development conditions")
    parser.add_argument("--baseline-config", default="configs/baselines.yaml")
    args = parser.parse_args()
    grid = [
        ("none", 0.0),
        ("noise_snr_db", 20.0),
        ("gain_db", -3.0),
        ("lowpass_hz", 5000.0),
        ("requantize_bits", 8.0),
    ]
    if args.grid:
        import yaml
        config = yaml.safe_load(Path(args.grid).read_text(encoding="utf-8"))
        grid = [("none", 0.0)] + [(name, float(value)) for name, values in config["attacks"].items() for value in values]
    import yaml
    baseline_config = yaml.safe_load(Path(args.baseline_config).read_text(encoding="utf-8"))
    rows = run_baseline_file(args.audio, grid, ffmpeg=args.ffmpeg, max_seconds=args.seconds,
                             baseline_config=baseline_config)
    write_rows(rows, args.output)
    print(f"wrote {len(rows)} rows to {Path(args.output).resolve()}")
    for row in rows:
        print(row["method"], row["attack"], row["attack_value"], "BER", row["ber"])


if __name__ == "__main__":
    main()

