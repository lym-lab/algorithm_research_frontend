"""Align phone recordings to their playback sources and measure three pairs."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from scipy.signal import correlate, stft


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "algorithms" / "a022_echomark"))
from experiment import load_at_rate, objective_metrics, write_wav


RATE = 16000
HOP = 160


def decode(path):
    result = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
         "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1"],
        check=True, capture_output=True,
    )
    return np.frombuffer(result.stdout, dtype="<f4")


def envelope(audio):
    blocks = audio[:len(audio) // HOP * HOP].reshape(-1, HOP)
    return np.log1p(100 * np.sqrt(np.mean(blocks ** 2, axis=1)))


def align(source, phone):
    reference, recording = envelope(source), envelope(phone)
    length = len(reference)
    if len(recording) < length:
        raise ValueError("Recording shorter than the playback source")
    centered = reference - reference.mean()
    cumulative = np.r_[0, np.cumsum(recording, dtype=float)]
    squares = np.r_[0, np.cumsum(recording ** 2, dtype=float)]
    sums = cumulative[length:] - cumulative[:-length]
    energy = squares[length:] - squares[:-length] - sums ** 2 / length
    scores = correlate(recording, centered, mode="valid") / (
        np.linalg.norm(centered) * np.sqrt(np.maximum(energy, 1e-12))
    )
    start = int(np.argmax(scores)) * HOP
    if start + len(source) > len(phone):
        start = len(phone) - len(source)
    return phone[start:start + len(source)], start / RATE, float(np.max(scores))


def spectral_align(source, phone):
    """Match normalized speech-band spectrogram changes to the playback."""
    def features(audio):
        _, _, spectrum = stft(audio, fs=RATE, nperseg=400, noverlap=240, boundary=None, padded=False)
        bands = np.array([np.mean(np.abs(spectrum[a:b]) ** 2, axis=0)
                          for a, b in zip((4, 8, 16, 32, 64), (8, 16, 32, 64, 110))])
        logged = np.log(bands + 1e-10)
        return np.diff(logged, axis=1)

    ref, rec = features(source), features(phone)
    count = ref.shape[1]
    numerator = sum(correlate(y, x, mode="valid") for x, y in zip(ref, rec))
    energy = sum(np.convolve(y * y, np.ones(count), mode="valid") for y in rec)
    scores = numerator / np.sqrt(np.maximum(np.sum(ref * ref) * energy, 1e-12))
    best = int(np.argmax(scores))
    start = min(best * HOP, len(phone) - len(source))
    return phone[start:start + len(source)], start / RATE, float(scores[best])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    samples = ROOT / "public" / "samples" / "a022_echomark"
    playback = ROOT / "outputs" / "phone-playback"
    pairs = [
        ("01", samples / "chinese_original_normalized.wav", samples / "chinese_protected.wav"),
        ("02", playback / "02_BAC009S0765W0307_original.wav", playback / "02_BAC009S0765W0307_protected.wav"),
        ("03", playback / "03_BAC009S0766W0146_original.wav", playback / "03_BAC009S0766W0146_protected.wav"),
    ]
    rows, checks = [], []
    for label, original, protected in pairs:
        sources = [load_at_rate(path, RATE) for path in (original, protected)]
        aligned = []
        for role, suffix, source in zip(("clean", "protected"), ("原音重录", "保护音重录"), sources):
            audio = decode(args.recordings / f"{label}{suffix}.m4a")
            _, start, score = align(source, audio)
            segment, spectral_start, spectral_score = spectral_align(source, audio)
            aligned.append(segment)
            checks.append(dict(pair=label, condition=role, recording_seconds=round(len(audio) / RATE, 3),
                               source_seconds=round(len(source) / RATE, 3), window_start_seconds=round(start, 3),
                               envelope_match=round(score, 4),
                               spectral_start_seconds=round(spectral_start, 3),
                               spectral_match=round(spectral_score, 4),
                               start_disagreement_seconds=round(abs(start - spectral_start), 3),
                               full_window_fits=True))
            write_wav(args.output / f"{label}_{role}_aligned.wav", RATE, segment)
        for name, reference, candidate in (
            ("digital_clean_vs_protected", *sources),
            ("phone_clean_vs_protected", *aligned),
        ):
            rows.append(dict(pair=label, comparison=name, **objective_metrics(reference, candidate, RATE)))
    for name, records in (("metrics.csv", rows), ("alignment_checks.csv", checks)):
        with (args.output / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
