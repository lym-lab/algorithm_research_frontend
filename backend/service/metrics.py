"""Experiment metrics for the existing extractor and its repeated payload."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .engine_adapter import ExtractResult, hex_to_bits


@dataclass
class MetricsResult:
    ber_synced: float | None
    sync_success_rate: float | None
    coverage: float | None
    exact_match: bool
    id_status: str
    valid_blocks: int
    total_blocks: int
    expected_blocks: int | None
    expected_payload_bits: int | None
    wrong_bits: int
    compared_bits: int
    covered_payload_bits: int | None
    extra_detected_blocks: int | None
    frames_tested: int
    snr_db: float | None
    time_s: float
    failure_reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


def compute_snr_db(clean_audio: np.ndarray, marked_audio: np.ndarray) -> float | None:
    """Compare corresponding samples. Callers must establish time alignment."""
    clean = np.asarray(clean_audio, dtype=np.float64)
    marked = np.asarray(marked_audio, dtype=np.float64)
    if clean.shape != marked.shape or clean.size == 0:
        return None
    signal = float(np.sum(clean ** 2))
    noise = float(np.sum((clean - marked) ** 2))
    if not np.isfinite(signal) or not np.isfinite(noise) or signal <= 0 or noise <= 0:
        return None
    return float(10 * (np.log10(signal) - np.log10(noise)))


def evaluate_run(
    original_payload_hex: str,
    extracted: ExtractResult,
    clean_audio: np.ndarray,
    marked_audio: np.ndarray,
    seconds: float,
    *,
    expected_blocks: int | None = None,
) -> MetricsResult:
    """Evaluate BER over all sync-passing blocks; count coverage by block ordinal."""
    if expected_blocks is not None and (type(expected_blocks) is not int or expected_blocks < 0):
        raise ValueError("expected_blocks must be a nonnegative integer")

    orig_hex = original_payload_hex.strip().upper()
    orig_bits = hex_to_bits(orig_hex, 32)
    payload_width = orig_bits.size
    total_blocks = len(extracted.blocks)
    valid_blocks = wrong_bits = compared_bits = covered_bits = 0
    for index, block in enumerate(extracted.blocks):
        if not block.sync_ok:
            continue
        valid_blocks += 1
        if block.payload_bits is None:
            continue
        bits = np.asarray(block.payload_bits)
        if bits.shape != orig_bits.shape or not np.all((bits == 0) | (bits == 1)):
            continue
        wrong_bits += int(np.count_nonzero(bits != orig_bits))
        compared_bits += payload_width
        if expected_blocks is not None and index < expected_blocks:
            covered_bits += payload_width

    if extracted.error_code == "PAYLOAD_CONFLICT":
        id_status = "conflict"
    elif extracted.ok and extracted.payload_hex is not None:
        id_status = "correct" if extracted.payload_hex == orig_hex else "incorrect"
    else:
        id_status = "unavailable"

    expected_bits = expected_blocks * payload_width if expected_blocks is not None else None
    return MetricsResult(
        ber_synced=wrong_bits / compared_bits if compared_bits else None,
        sync_success_rate=valid_blocks / total_blocks if total_blocks else None,
        coverage=covered_bits / expected_bits if expected_bits else None,
        exact_match=id_status == "correct",
        id_status=id_status,
        valid_blocks=valid_blocks,
        total_blocks=total_blocks,
        expected_blocks=expected_blocks,
        expected_payload_bits=expected_bits,
        wrong_bits=wrong_bits,
        compared_bits=compared_bits,
        covered_payload_bits=covered_bits if expected_blocks is not None else None,
        extra_detected_blocks=max(0, total_blocks - expected_blocks) if expected_blocks is not None else None,
        frames_tested=int(extracted.metadata.get("extracted_bits", 0)),
        snr_db=compute_snr_db(clean_audio, marked_audio),
        time_s=float(seconds),
        failure_reason=extracted.error_code or {
            "incorrect": "PAYLOAD_MISMATCH",
            "unavailable": "NO_PAYLOAD",
        }.get(id_status),
        details={"expected_hex": orig_hex, "recovered_hex": extracted.payload_hex},
    )
