"""Paired input-side intelligibility evaluation under simulated background noise."""

import csv
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from pystoi import stoi
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "algorithms" / "a022_echomark"))
from echomark import apply_echomark
from experiment import mono


def main():
    corpus = ROOT / "outputs" / "aishell-test-subset"
    output = ROOT / "outputs" / "background-noise"
    output.mkdir(parents=True, exist_ok=True)
    with (corpus / "manifest.csv").open(encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))
    rows = []
    for index, sample in enumerate(samples):
        rate, raw = wavfile.read(corpus / (sample["utterance"] + ".wav"))
        clean = mono(raw)
        protected, _ = apply_echomark(clean, rate, base_delay_ms=100, alpha=1.2,
                                     noise_variance=0.0005, seed=42)
        protected = protected * (np.linalg.norm(clean) / np.linalg.norm(protected))
        rng = np.random.default_rng(1200 + index)
        noise = sosfilt(butter(2, (250, 3500), btype="bandpass", fs=rate, output="sos"),
                        rng.standard_normal(len(clean)))
        noise *= np.linalg.norm(clean) / np.linalg.norm(noise)
        for label, gain in (("quiet", 0), ("20dB", 0.1), ("10dB", 10 ** -0.5)):
            plain = float(stoi(clean, clean + gain * noise, rate))
            marked = float(stoi(clean, protected + gain * noise, rate))
            rows.append(dict(utterance=sample["utterance"], speaker=sample["speaker"], condition=label,
                             clean_stoi=plain, protected_stoi=marked, penalty=plain - marked))
    summary = []
    for label in ("quiet", "20dB", "10dB"):
        subset = [r for r in rows if r["condition"] == label]
        summary.append(dict(condition=label, samples=len(subset),
                            **{key: round(mean(r[key] for r in subset), 5)
                               for key in ("clean_stoi", "protected_stoi", "penalty")}))
    for filename, records in (("paired_results.csv", rows), ("summary.csv", summary)):
        with (output / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(summary)


if __name__ == "__main__":
    main()
