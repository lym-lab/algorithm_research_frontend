from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Iterable

import numpy as np

from . import attacks
from .audio import load_audio, pcm16_roundtrip
from .baselines import PhaseCodingWatermarker, QIMWatermarker, SSAWWatermarker
from .bits import random_bits
from .metrics import classification_metrics, psnr_db, snr_db
from .manifest import sha256_file


def baseline_methods(config: dict | None = None):
    settings = config or {}
    return {
        "qim": QIMWatermarker(**settings.get("qim", {})),
        "ssaw": SSAWWatermarker(**settings.get("ssaw", {})),
        "phase": PhaseCodingWatermarker(**settings.get("phase", {})),
    }


def apply_attack(name: str, value: float, audio: np.ndarray, sample_rate: int, seed: int, ffmpeg=None) -> np.ndarray:
    if name == "none":
        return audio.copy()
    if name == "noise_snr_db":
        return attacks.additive_noise(audio, value, seed)
    if name == "gain_db":
        return attacks.gain(audio, value)
    if name == "lowpass_hz":
        return attacks.lowpass(audio, sample_rate, value)
    if name == "highpass_hz":
        return attacks.highpass(audio, sample_rate, value)
    if name == "time_scale":
        return attacks.time_scale(audio, value)
    if name == "pitch_semitones":
        return attacks.pitch_shift(audio, value, sample_rate)
    if name == "crop_fraction":
        return attacks.crop(audio, value)
    if name == "jitter_probability":
        return attacks.jitter(audio, value, seed)
    if name == "requantize_bits":
        return attacks.requantize(audio, int(value))
    if name == "mp3_kbps":
        return attacks.mp3_roundtrip(audio, sample_rate, int(value), ffmpeg)
    raise ValueError(f"unsupported attack {name!r}")


def run_baseline_file(
    audio_path: str | Path,
    attack_grid: Iterable[tuple[str, float]],
    payload_bits: int = 32,
    seed: int = 3801,
    methods: Iterable[str] = ("qim", "ssaw", "phase"),
    ffmpeg=None,
    max_seconds: float | None = None,
    baseline_config: dict | None = None,
) -> list[dict]:
    sample_rate, clean = load_audio(audio_path, 16000, ffmpeg)
    if max_seconds is not None:
        clean = clean[: int(round(max_seconds * sample_rate))]
    payload = random_bits(payload_bits, seed)
    rows = []
    available = baseline_methods(baseline_config)
    source_hash = sha256_file(Path(audio_path))
    for method_name in methods:
        method = available[method_name]
        embed_start = time.perf_counter()
        marked, metadata = method.embed(clean, payload, sample_rate)
        marked = pcm16_roundtrip(marked)
        embedded_samples = ((payload_bits * metadata.repetitions - 1) * metadata.hop_length
                            + metadata.frame_length)
        embed_seconds = time.perf_counter() - embed_start
        for attack_name, attack_value in attack_grid:
            attack_start = time.perf_counter()
            attacked = pcm16_roundtrip(apply_attack(attack_name, attack_value, marked, sample_rate, seed, ffmpeg))
            attack_seconds = time.perf_counter() - attack_start
            extract_start = time.perf_counter()
            predicted = method.extract(attacked, metadata)
            extract_seconds = time.perf_counter() - extract_start
            rows.append(
                {
                    "source_id": Path(audio_path).stem,
                    "source_sha256": source_hash,
                    "method": method_name,
                    "method_version": metadata.version,
                    "method_config": json.dumps(asdict(method), sort_keys=True),
                    "seed": seed,
                    "payload_bits": payload_bits,
                    "audio_samples": len(clean),
                    "embedded_samples": embedded_samples,
                    "quantization": "pcm16_before_and_after_attack",
                    "alignment": "declared_origin_no_oracle_alignment",
                    "attack": attack_name,
                    "attack_value": attack_value,
                    "embed_seconds": embed_seconds,
                    "attack_seconds": attack_seconds,
                    "extract_seconds": extract_seconds,
                    "watermarked_snr_db": snr_db(clean, marked),
                    "watermarked_psnr_db": psnr_db(clean, marked),
                    "embedded_region_snr_db": snr_db(clean[:embedded_samples], marked[:embedded_samples]),
                    "embedded_region_psnr_db": psnr_db(clean[:embedded_samples], marked[:embedded_samples]),
                    **classification_metrics(payload, predicted),
                }
            )
    return rows


def write_rows(rows: list[dict], output: str | Path) -> None:
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix.lower() == ".json":
        destination.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return
    with destination.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

