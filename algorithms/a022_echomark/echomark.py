"""EchoMark digital core reproduction for WAV files.

This module implements the paper's four-layer randomized echo model.  It does
not claim to replace the paper's physical playback and re-recording stage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def _as_float32(data: np.ndarray) -> np.ndarray:
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        return data.astype(np.float32) / max(abs(info.min), info.max)
    return data.astype(np.float32)


def _metrics(clean: np.ndarray, protected: np.ndarray) -> dict[str, float]:
    signal = float(np.sum(clean * clean))
    noise = float(np.sum((clean - protected) ** 2))
    dot = float(np.sum(clean * protected))
    clean_square = float(np.sum(clean * clean))
    protected_square = float(np.sum(protected * protected))
    return {
        "snr_db": round(10 * np.log10((signal + 1e-12) / (noise + 1e-12)), 3),
        "waveform_correlation": round(dot / np.sqrt((clean_square + 1e-12) * (protected_square + 1e-12)), 5),
        "original_rms": round(float(np.sqrt(np.mean(clean * clean))), 6),
        "protected_rms": round(float(np.sqrt(np.mean(protected * protected))), 6),
        "protected_peak": round(float(np.max(np.abs(protected))), 6),
    }


def apply_echomark(
    audio: np.ndarray,
    sample_rate: int,
    *,
    base_delay_ms: float = 100,
    alpha: float = 1.2,
    noise_variance: float = 0.0005,
    jitter_samples: int = 50,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Apply four randomized echo layers and return audio plus a report."""
    if audio.ndim == 1:
        audio = audio[:, None]
    base_delay = max(1, round(sample_rate * base_delay_ms / 1000))
    delay_rng = np.random.default_rng(seed)
    jitter = lambda scale=1: int(delay_rng.integers(-jitter_samples * scale, jitter_samples * scale + 1))
    delays = [base_delay, base_delay * 2, max(1, base_delay + jitter()), max(1, base_delay * 3 + jitter(2))]
    gains = [alpha, alpha / 2, alpha / 3, alpha / 4]
    fade = np.linspace(1.0, 0.5, audio.shape[0], dtype=np.float32)
    protected = np.empty_like(audio, dtype=np.float32)
    for channel in range(audio.shape[1]):
        clean = audio[:, channel]
        echo = np.zeros_like(clean)
        for delay, gain in zip(delays, gains):
            if delay < len(clean):
                echo[delay:] += gain * clean[:-delay]
        noise_rng = np.random.default_rng(seed + channel * 7919)
        noise = noise_rng.normal(0.0, np.sqrt(noise_variance), len(clean)).astype(np.float32)
        protected[:, channel] = clean + echo * fade + noise
    peak = float(np.max(np.abs(protected)))
    normalization = min(1.0, 0.98 / peak) if peak else 1.0
    protected *= normalization
    report = {
        "algorithm": "EchoMark digital reproduction",
        "paper": "EchoMark: A Practical Audio Disruption Scheme for Anti-Synthesis Protection",
        "sample_rate_hz": sample_rate,
        "channels": audio.shape[1],
        "duration_seconds": round(audio.shape[0] / sample_rate, 3),
        "echo_layers": 4,
        "base_delay_ms": base_delay_ms,
        "realized_delays_ms": [round(delay * 1000 / sample_rate, 3) for delay in delays],
        "layer_gains": [round(gain, 6) for gain in gains],
        "alpha": alpha,
        "noise_variance": noise_variance,
        "jitter_samples": jitter_samples,
        "seed": seed,
        "normalization_factor": round(normalization, 6),
        "metrics": [
            {"channel": channel + 1, **_metrics(audio[:, channel], protected[:, channel])}
            for channel in range(audio.shape[1])
        ],
        "limitation": "Digital reproduction only. The paper's over-the-air setting requires physical playback and re-recording.",
    }
    return protected.squeeze(axis=1) if protected.shape[1] == 1 else protected, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply the EchoMark four-layer echo defense to a PCM WAV file.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--base-delay-ms", type=float, default=100)
    parser.add_argument("--alpha", type=float, default=1.2)
    parser.add_argument("--noise-variance", type=float, default=0.0005)
    parser.add_argument("--jitter-samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    sample_rate, raw = wavfile.read(args.input)
    audio = _as_float32(raw)
    protected, report = apply_echomark(
        audio,
        sample_rate,
        base_delay_ms=args.base_delay_ms,
        alpha=args.alpha,
        noise_variance=args.noise_variance,
        jitter_samples=args.jitter_samples,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(args.output, sample_rate, np.int16(np.clip(protected, -1, 1) * 32767))
    report_path = args.report or args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "report": str(report_path), "metrics": report["metrics"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
