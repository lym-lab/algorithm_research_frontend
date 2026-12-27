"""Controlled EchoMark evaluation and baseline experiments.

This script adds the objective evaluation layer used by the paper: segmental
SNR, STOI and PESQ.  It also compares EchoMark with Gaussian noise, ordinary
reverberation and a deterministic single echo.  It does not fabricate voice
cloning results; cloned outputs can be supplied later as additional WAV pairs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pesq import pesq
from pystoi import stoi
from scipy.io import wavfile
from scipy.signal import fftconvolve, resample_poly, wiener

from echomark import _as_float32, apply_echomark


def mono(audio: np.ndarray) -> np.ndarray:
    audio = _as_float32(audio)
    return audio if audio.ndim == 1 else np.mean(audio, axis=1)


def peak_normalize(audio: np.ndarray, limit: float = 0.98) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    return audio * min(1.0, limit / peak) if peak else audio.copy()


def align_pair(reference: np.ndarray, degraded: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Align a re-recording to its reference using up to 1 s lag."""
    max_lag = min(sample_rate, len(reference) - 1, len(degraded) - 1)
    if max_lag <= 0:
        return reference[:0], degraded[:0]
    ref_env = np.abs(reference)
    deg_env = np.abs(degraded)
    correlation = fftconvolve(deg_env, ref_env[::-1], mode="full")
    center = len(reference) - 1
    lo, hi = center - max_lag, center + max_lag + 1
    lag = int(np.argmax(correlation[lo:hi]) + lo - center)
    if lag >= 0:
        degraded = degraded[lag:]
    else:
        reference = reference[-lag:]
    length = min(len(reference), len(degraded))
    return reference[:length], degraded[:length]


def segmental_snr(reference: np.ndarray, degraded: np.ndarray, sample_rate: int) -> float:
    frame = max(1, round(sample_rate * 0.02))
    values: list[float] = []
    for start in range(0, len(reference) - frame + 1, frame):
        clean = reference[start : start + frame]
        test = degraded[start : start + frame]
        signal = float(np.sum(clean * clean))
        if signal < 1e-8:
            continue
        error = float(np.sum((clean - test) ** 2))
        values.append(float(np.clip(10 * np.log10((signal + 1e-12) / (error + 1e-12)), -10, 35)))
    return round(float(np.mean(values)) if values else float("nan"), 4)


def objective_metrics(reference: np.ndarray, degraded: np.ndarray, sample_rate: int) -> dict[str, float]:
    reference, degraded = align_pair(reference, degraded, sample_rate)
    if len(reference) < sample_rate // 2:
        raise ValueError("Aligned audio is shorter than 0.5 seconds.")
    target_rate = 16000
    if sample_rate != target_rate:
        divisor = int(np.gcd(sample_rate, target_rate))
        reference_16k = resample_poly(reference, target_rate // divisor, sample_rate // divisor)
        degraded_16k = resample_poly(degraded, target_rate // divisor, sample_rate // divisor)
    else:
        reference_16k, degraded_16k = reference, degraded
    length = min(len(reference_16k), len(degraded_16k))
    reference_16k = np.clip(reference_16k[:length], -1, 1).astype(np.float64)
    degraded_16k = np.clip(degraded_16k[:length], -1, 1).astype(np.float64)
    correlation = float(np.corrcoef(reference_16k, degraded_16k)[0, 1])
    return {
        "snrseg_db": segmental_snr(reference, degraded, sample_rate),
        "stoi": round(float(stoi(reference, degraded, sample_rate, extended=False)), 5),
        "pesq_wb": round(float(pesq(target_rate, reference_16k, degraded_16k, "wb")), 5),
        "correlation": round(correlation, 5),
    }


def gaussian_noise(audio: np.ndarray, variance: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return peak_normalize(audio + rng.normal(0, np.sqrt(variance), len(audio)).astype(np.float32))


def single_echo(audio: np.ndarray, sample_rate: int, delay_ms: float, gain: float) -> np.ndarray:
    delay = max(1, round(sample_rate * delay_ms / 1000))
    result = audio.copy()
    if delay < len(audio):
        result[delay:] += gain * audio[:-delay]
    return peak_normalize(result)


def ordinary_reverb(audio: np.ndarray, sample_rate: int, seed: int) -> np.ndarray:
    """A fixed exponentially decaying room impulse response baseline."""
    rng = np.random.default_rng(seed)
    length = max(2, round(sample_rate * 0.35))
    time = np.arange(length) / sample_rate
    impulse = np.exp(-time / 0.11) * rng.normal(0, 0.025, length)
    impulse[0] = 1.0
    for delay_ms, gain in ((18, 0.38), (43, 0.24), (87, 0.14)):
        index = min(length - 1, round(sample_rate * delay_ms / 1000))
        impulse[index] += gain
    result = fftconvolve(audio, impulse, mode="full")[: len(audio)]
    return peak_normalize(result.astype(np.float32))


def sanitization_variants(audio: np.ndarray, sample_rate: int) -> dict[str, np.ndarray]:
    """Representative low-cost purification attacks for robustness screening."""
    smooth = wiener(audio, mysize=max(3, round(sample_rate * 0.003) | 1)).astype(np.float32)
    pre_emphasis = np.empty_like(audio)
    pre_emphasis[0] = audio[0]
    pre_emphasis[1:] = audio[1:] - 0.75 * audio[:-1]
    return {
        "wiener_denoise": peak_normalize(smooth),
        "pre_emphasis": peak_normalize(pre_emphasis),
    }


def write_wav(path: Path, sample_rate: int, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sample_rate, np.int16(np.clip(audio, -1, 1) * 32767))


def load_at_rate(path: Path, target_rate: int) -> np.ndarray:
    source_rate, raw = wavfile.read(path)
    audio = mono(raw)
    if source_rate != target_rate:
        divisor = int(np.gcd(source_rate, target_rate))
        audio = resample_poly(audio, target_rate // divisor, source_rate // divisor).astype(np.float32)
    return audio


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EchoMark objective metrics and controlled baselines.")
    parser.add_argument("input", type=Path, help="Clean PCM WAV")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--base-delay-ms", type=float, default=100)
    parser.add_argument("--alpha", type=float, default=1.2)
    parser.add_argument("--noise-variance", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rerecorded-clean", type=Path, help="Phone re-recording of the clean playback")
    parser.add_argument("--rerecorded-protected", type=Path, help="Phone re-recording of the EchoMark playback")
    parser.add_argument("--clone-clean", type=Path, help="Cloned output produced from the clean reference")
    parser.add_argument("--clone-protected", type=Path, help="Cloned output produced from the protected reference")
    args = parser.parse_args()

    sample_rate, raw = wavfile.read(args.input)
    clean = mono(raw)
    protected, report = apply_echomark(
        clean,
        sample_rate,
        base_delay_ms=args.base_delay_ms,
        alpha=args.alpha,
        noise_variance=args.noise_variance,
        seed=args.seed,
    )
    variants = {
        "clean": clean,
        "echomark": protected,
        "gaussian_noise": gaussian_noise(clean, args.noise_variance, args.seed),
        "ordinary_reverb": ordinary_reverb(clean, sample_rate, args.seed),
        "single_echo": single_echo(clean, sample_rate, args.base_delay_ms, args.alpha),
    }
    variants.update({f"echomark_{name}": value for name, value in sanitization_variants(protected, sample_rate).items()})

    rows: list[dict[str, float | str]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, audio in variants.items():
        write_wav(args.output_dir / f"{name}.wav", sample_rate, audio)
        metrics = objective_metrics(clean, audio, sample_rate)
        rows.append({"condition": name, **metrics})

    payload = {
        "input": str(args.input),
        "sample_rate_hz": sample_rate,
        "duration_seconds": round(len(clean) / sample_rate, 3),
        "parameters": report,
        "results": rows,
        "interpretation_limit": "Metrics compare source quality. Defense efficacy still requires cloned outputs from clean and protected references.",
    }
    if bool(args.rerecorded_clean) != bool(args.rerecorded_protected):
        parser.error("--rerecorded-clean and --rerecorded-protected must be supplied together")
    if args.rerecorded_clean and args.rerecorded_protected:
        phone_clean = load_at_rate(args.rerecorded_clean, sample_rate)
        phone_protected = load_at_rate(args.rerecorded_protected, sample_rate)
        physical_clean, physical_protected = align_pair(phone_clean, phone_protected, sample_rate)
        payload["physical_rerecording"] = {
            "clean_path": str(args.rerecorded_clean),
            "protected_path": str(args.rerecorded_protected),
            "metrics_clean_r_vs_protected_r": objective_metrics(physical_clean, physical_protected, sample_rate),
        }
    if bool(args.clone_clean) != bool(args.clone_protected):
        parser.error("--clone-clean and --clone-protected must be supplied together")
    if args.clone_clean and args.clone_protected:
        clone_clean = load_at_rate(args.clone_clean, sample_rate)
        clone_protected = load_at_rate(args.clone_protected, sample_rate)
        clone_clean, clone_protected = align_pair(clone_clean, clone_protected, sample_rate)
        payload["voice_cloning"] = {
            "clean_reference_clone": str(args.clone_clean),
            "protected_reference_clone": str(args.clone_protected),
            "metrics_baseline_clone_vs_defended_clone": objective_metrics(clone_clean, clone_protected, sample_rate),
            "warning": "Use identical target text and model settings. Add speaker-embedding similarity for a full biometric evaluation.",
        }
    (args.output_dir / "experiment.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output_dir / "experiment.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
