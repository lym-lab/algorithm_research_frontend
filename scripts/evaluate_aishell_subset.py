"""Evaluate EchoMark and its input-side baselines on the AISHELL-1 subset."""

import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import mean, stdev
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "algorithms" / "a022_echomark"))

from echomark import apply_echomark
from experiment import gaussian_noise, mono, objective_metrics, ordinary_reverb, single_echo
from scipy.io import wavfile


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    started = datetime.now(timezone.utc)
    inputs = ROOT / "outputs" / "aishell-test-subset"
    output = ROOT / "outputs" / "aishell-test-results"
    output.mkdir(parents=True, exist_ok=True)
    with (inputs / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        manifest = list(csv.DictReader(stream))

    delay, alpha, variance, seed = 100, 1.2, 0.0005, 42
    rows = []
    seconds = 0.0
    for index, sample in enumerate(manifest, 1):
        path = inputs / f"{sample['utterance']}.wav"
        if hashlib.sha256(path.read_bytes()).hexdigest() != sample["sha256"]:
            raise ValueError(f"Input hash mismatch for {path.name}")
        rate, raw = wavfile.read(path)
        clean = mono(raw)
        seconds += len(clean) / rate
        protected, _ = apply_echomark(
            clean, rate, base_delay_ms=delay, alpha=alpha, noise_variance=variance, seed=seed
        )
        variants = {
            "clean": clean,
            "gaussian_noise": gaussian_noise(clean, variance, seed),
            "ordinary_reverb": ordinary_reverb(clean, rate, seed),
            "single_echo": single_echo(clean, rate, delay, alpha),
            "echomark": protected,
        }
        for condition, audio in variants.items():
            rows.append({"utterance": sample["utterance"], "speaker": sample["speaker"],
                         "duration_seconds": round(len(clean) / rate, 3),
                         "condition": condition, **objective_metrics(clean, audio, rate)})
        if index % 10 == 0:
            print(f"{index}/{len(manifest)}", flush=True)

    summary = []
    for condition in variants:
        group = [row for row in rows if row["condition"] == condition]
        result = {"condition": condition, "utterances": len(group)}
        for metric in ("stoi", "pesq_wb", "snrseg_db", "correlation"):
            values = [row[metric] for row in group]
            result[f"{metric}_mean"] = round(mean(values), 5)
            result[f"{metric}_sd"] = round(stdev(values), 5)
        summary.append(result)
    write_csv(output / "paired_results.csv", rows)
    write_csv(output / "summary.csv", summary)
    metadata = {
        "dataset": "TwinkStart/AISHELL-1, default/test",
        "utterances": len(manifest),
        "speakers": len({row["speaker"] for row in manifest}),
        "duration_seconds": round(seconds, 3),
        "condition_records": len(rows),
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "pystoi", "pesq")},
        "input_manifest_sha256": hashlib.sha256((inputs / "manifest.csv").read_bytes()).hexdigest(),
        "parameters": dict(base_delay_ms=delay, alpha=alpha, noise_variance=variance, seed=seed),
        "scope": "Digital input-side quality; descriptive SD across utterances",
    }
    (output / "run_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(metadata, flush=True)


if __name__ == "__main__":
    main()
