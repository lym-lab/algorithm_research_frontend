"""Run the paper's Tables 7–16 attack conditions on prepared A053 WAVs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfiltfilt

from run_experiments import _KEY, _WATERMARK_SEED, _sha256, compensated_metrics, mp3_roundtrip
from src.compensated_extract import _energies
from src.dtcwt_transform import FRAME_SIZE, LOWPASS_SIZE
from src.frct import frct_matrix
from src.henon import mask_watermark
from src.watermark import SAMPLE_RATE, _PCM_SCALE, _extract_frames, _read_wav


_CONDITIONS = {
    "clean": (None,),
    "awgn_db": (30, 20, 18),
    "resample_hz": (22050, 11025, 8000),
    "requantize_bits": (8, 24),
    "lowpass_hz": (4000, 500),
    "highpass_hz": (200,),
    "echo": ((50, 0.05), (300, 0.40)),
    "mp3_kbps": (128, 112, 64, 32),
    "amplitude": (1.2, 1.1, 0.9, 0.8),
    "zero_percent": (10, 20, 30, 40),
    "shift_samples": (5, 10, 20, 50, 100, 150),
    "duration_change_percent": (1, -1, 5, -5),
}
_SEED = 532
_DELTA = 0.2
_PROFILES = ("baseline", "margin_0200")


def _resample(samples, rate_from, rate_to):
    factor = Fraction(rate_to, rate_from)
    return resample_poly(samples, factor.numerator, factor.denominator)


def _write_attacked(path, samples):
    values = np.rint(samples * _PCM_SCALE)
    saturated = int(np.count_nonzero((values < -_PCM_SCALE) | (values >= _PCM_SCALE)))
    pcm = np.clip(values, -_PCM_SCALE, _PCM_SCALE - 1).astype(np.int16)
    wavfile.write(path, SAMPLE_RATE, pcm)
    return saturated


def _attack(source, folder, marked, kind, value):
    path = folder / "attacked.wav"
    details = {}
    if kind == "clean":
        return source, details
    if kind == "mp3_kbps":
        mp3_roundtrip(source, path, value)
        return path, details
    if kind == "duration_change_percent":
        tempo = 1 / (1 + value / 100)
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(source),
            "-af", f"atempo={tempo:.12g}", "-c:a", "pcm_s16le", str(path),
        ], check=True)
        return path, details

    if kind == "awgn_db":
        noise = np.random.default_rng(_SEED).normal(size=marked.size)
        noise *= np.linalg.norm(marked) / (10**(value / 20) * np.linalg.norm(noise))
        attacked = marked + noise
    elif kind == "resample_hz":
        attacked = _resample(_resample(marked, SAMPLE_RATE, value), value, SAMPLE_RATE)[:marked.size]
    elif kind == "requantize_bits":
        attacked = np.clip(np.rint(128 * marked), -128, 127) / 128 if value == 8 else marked
    elif kind in ("lowpass_hz", "highpass_hz"):
        band = kind.removesuffix("_hz")
        attacked = sosfiltfilt(butter(4, value, band, fs=SAMPLE_RATE, output="sos"), marked)
    elif kind == "echo":
        milliseconds, gain = value
        delay = round(SAMPLE_RATE * milliseconds / 1000)
        attacked = marked.copy()
        attacked[delay:] += gain * marked[:-delay]
    elif kind == "amplitude":
        attacked = value * marked
    elif kind == "zero_percent":
        attacked = marked.copy()
        positions = np.random.default_rng(_SEED).permutation(marked.size)
        attacked[positions[:round(marked.size * value / 100)]] = 0
    elif kind == "shift_samples":
        attacked = np.pad(marked, (value, 0))[:marked.size]
    else:
        raise ValueError(f"unrecognized condition: {kind}")
    details["clipped_samples"] = _write_attacked(path, attacked)
    if kind == "awgn_db":
        distortion = np.linalg.norm(_read_wav(path) - marked)
        details["actual_noise_snr_db"] = float(20 * np.log10(np.linalg.norm(marked) / distortion))
    return path, details


def _study(job):
    source, marked_dir, profile, include_compensation = job
    original = _read_wav(source)
    watermarked = marked_dir / f"{source.stem}_{profile}.wav"
    marked = _read_wav(watermarked)
    if marked.shape != original.shape:
        raise ValueError(f"audio length differs for {watermarked}")
    declared = original.size // FRAME_SIZE
    bits = np.random.default_rng(_WATERMARK_SEED).integers(0, 2, size=declared, dtype=np.uint8)
    encrypted = mask_watermark(bits, _KEY)
    matrix = frct_matrix(LOWPASS_SIZE, 0.2, a1=0.16)
    energy_norm = profile in ("norm_energy", "norm_energy_pcm")
    conditions = []
    for kind, values in _CONDITIONS.items():
        for value in values:
            with TemporaryDirectory() as scratch:
                path, details = _attack(watermarked, Path(scratch), marked, kind, value)
                samples = _read_wav(path)
                inspected = min(declared, samples.size // FRAME_SIZE)
                frames = samples[:inspected * FRAME_SIZE].reshape(-1, FRAME_SIZE)
                if energy_norm:
                    detected = np.sqrt(_energies(frames, matrix)) % _DELTA >= _DELTA / 2
                else:
                    detected = _extract_frames(frames, matrix, _DELTA)
                mismatch = int(np.count_nonzero(detected != encrypted[:inspected]))
                case = {
                    "kind": kind, "value": value, "decoded_samples": samples.size,
                    "compared_bits": inspected, "missing_bits": declared - inspected,
                    "wrong_bits": mismatch,
                    "ber_percent": 100 * mismatch / inspected if inspected else None,
                    **details,
                }
                if include_compensation and profile != "baseline" and (
                    kind in ("amplitude", "mp3_kbps")
                    or (kind == "shift_samples" and value <= 50)
                ):
                    radius = 64 if kind == "shift_samples" else 12
                    case["experimental_compensation"] = compensated_metrics(path, bits, 0.2, _DELTA, radius, energy_norm=energy_norm)
                conditions.append(case)
    error = original - marked
    distortion = np.dot(error, error)
    return {
        "track": source.name, "source_sha256": _sha256(source), "profile": profile,
        "marked_sha256": _sha256(watermarked), "payload_bits": declared,
        "duration_seconds": original.size / SAMPLE_RATE,
        "snr_db": float(10 * np.log10(np.dot(original, original) / distortion)) if distortion else None,
        "conditions": conditions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+", type=Path, help="original files used to create the prepared watermarked WAVs")
    parser.add_argument("--marked-dir", required=True, type=Path, help="contains <stem>_baseline.wav and <stem>_margin_0200.wav")
    parser.add_argument("--output", required=True, type=Path, help="new report JSON path")
    parser.add_argument("--workers", default=1, type=int)
    parser.add_argument("--profile", choices=(*_PROFILES, "norm_energy", "norm_energy_pcm"), action="append")
    parser.add_argument("--compensation", action="store_true", help="also test the experimental decoder for gain, MP3 and short shifts")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output.exists():
        parser.error("--output must be a new file")

    profiles = list(dict.fromkeys(args.profile or _PROFILES))
    jobs = [(path, args.marked_dir, profile, args.compensation) for path in args.wav for profile in profiles]
    tracks = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(_study, jobs):
            tracks.append(result)
            print(f"Measured {result['track']}: {result['profile']}", flush=True)
    report = {
        "paper_doi": "10.1038/s41598-023-45619-w", "delta": _DELTA,
        "watermark_seed": _WATERMARK_SEED, "attack_seed": _SEED,
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        "tracks": tracks,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
