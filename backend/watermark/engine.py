"""In-memory embedding orchestration over the existing paper algorithms."""

from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from io import StringIO

import numpy as np

from config import WatermarkConfig, InsufficientCapacityError, calculate_capacity
from embed_zero_demo import embed_bit_zero
from embed_one_demo import embed_bit_one
from lcbc import calculate_lcbc
from framing import build_reframe_plan
from payload import (
    PayloadBlockResult,
    payload_hex_to_bits,
    build_repeated_watermark,
    decode_repeated_watermark,
)


@dataclass(frozen=True)
class EmbedResult:
    ok: bool
    audio: np.ndarray | None
    error_code: str | None
    message: str
    metadata: dict


def embed_watermark(audio, sample_rate, payload_hex, config):
    """Embed complete repeated blocks; every failure returns audio=None.

    Accept only finite float64 arrays shaped (samples, 2). Existing single-frame
    functions own DCT, coefficient modification and IDCT. The caller's array is
    never passed to them directly. Threshold checks allow 1e-9 roundoff, as in
    the existing full demo. Frame indices are zero-based.
    """
    metadata = {
        "successful_frames": 0,
        "failed_frames": 0,
        "per_frame_diagnostics": [],
        "peak_before": None,
        "peak_after": None,
    }
    try:
        if not isinstance(config, WatermarkConfig):
            raise ValueError("config must be a WatermarkConfig")
        metadata.update(asdict(config))
        if not isinstance(audio, np.ndarray):
            raise ValueError("audio must be a NumPy ndarray")
        if audio.ndim != 2 or audio.shape[1] != 2 or audio.shape[0] == 0:
            raise ValueError("audio must be nonempty with shape (samples, 2)")
        if audio.dtype != np.dtype(np.float64):
            raise ValueError("audio dtype must be float64")
        if not np.all(np.isfinite(audio)):
            raise ValueError("audio must contain only finite samples")
        length = config.frame_length(sample_rate)
        if sample_rate % config.embed_rate_bps != 0:
            raise ValueError("sample_rate must be divisible by embed_rate_bps")
        coefficient_count = config.coefficient_count(sample_rate)
        payload_hex_to_bits(payload_hex, config)
        metadata.update(
            sample_rate=sample_rate,
            payload_hex=payload_hex.upper(),
            coefficient_count=coefficient_count,
            peak_before=float(np.max(np.abs(audio))),
        )
        capacity = calculate_capacity(len(audio), sample_rate, config)
    except InsufficientCapacityError as exc:
        metadata.update(asdict(exc.capacity))
        metadata["unattempted_frames"] = 0
        return EmbedResult(False, None, "INSUFFICIENT_CAPACITY", str(exc), metadata)
    except (TypeError, ValueError) as exc:
        return EmbedResult(False, None, "INVALID_ARGUMENT", str(exc), metadata)

    metadata.update(asdict(capacity))
    metadata["unattempted_frames"] = capacity.embedded_bits
    try:
        bits = build_repeated_watermark(payload_hex, capacity.repeat_count, config)
        if (not isinstance(bits, np.ndarray) or bits.ndim != 1
                or bits.size != capacity.embedded_bits or bits.dtype != np.uint8
                or not np.all((bits == 0) | (bits == 1))):
            raise ValueError("generated watermark must match embedded_bits and contain uint8 binary values")
    except Exception as exc:
        return EmbedResult(False, None, "WATERMARK_BUILD_FAILED", f"{type(exc).__name__}: {exc}", metadata)

    metadata["bit_zero_count"] = int(np.count_nonzero(bits == 0))
    metadata["bit_one_count"] = int(np.count_nonzero(bits == 1))
    marked = audio.copy()
    for index, value in enumerate(bits):
        bit = int(value)
        start, end = index * length, (index + 1) * length
        left = marked[start:end, 0].copy()
        right = marked[start:end, 1].copy()
        diagnostic = {
            "frame_index": index,
            "embedded_bit": bit,
            "rho_before": None,
            "rho_after": None,
            "alpha": None,
            "swap_count": None,
            "success": False,
            "failure_reason": None,
        }
        metadata["unattempted_frames"] -= 1
        try:
            rho_before = float(calculate_lcbc(left, right, config.gamma))
            diagnostic["rho_before"] = rho_before
            if not np.isfinite(rho_before):
                raise ValueError("LCBC before embedding is not finite")
            # Match the existing demo's suppression of legacy per-step prints.
            with redirect_stdout(StringIO()):
                if bit == 0:
                    new_left, new_right, alpha = embed_bit_zero(
                        left, right, gamma=config.gamma,
                        T0=config.t0, delta_alpha=config.alpha_step,
                    )
                    diagnostic["alpha"] = float(alpha)
                else:
                    new_left, new_right, swaps = embed_bit_one(
                        left, right, gamma=config.gamma, T1=config.t1,
                    )
                    diagnostic["swap_count"] = int(swaps)
            for channel in (new_left, new_right):
                if (not isinstance(channel, np.ndarray) or channel.shape != (length,)
                        or channel.dtype != np.float64 or not np.all(np.isfinite(channel))):
                    raise ValueError("algorithm output must be finite float64 arrays of frame length")
            rho_after = float(calculate_lcbc(new_left, new_right, config.gamma))
            diagnostic["rho_after"] = rho_after
            if not np.isfinite(rho_after):
                raise ValueError("LCBC after embedding is not finite")
            if (bit == 0 and rho_after < config.t0 - 1e-9
                    or bit == 1 and rho_after > config.t1 + 1e-9):
                raise RuntimeError(f"embedding threshold not met: bit={bit}, rho={rho_after}")
            marked[start:end, 0] = new_left
            marked[start:end, 1] = new_right
            diagnostic["success"] = True
            metadata["successful_frames"] += 1
        except Exception as exc:
            diagnostic["failure_reason"] = f"{type(exc).__name__}: {exc}"
            metadata["failed_frames"] += 1
            metadata["per_frame_diagnostics"].append(diagnostic)
            return EmbedResult(
                False, None, "EMBEDDING_FAILED",
                f"Frame {index} failed: {diagnostic['failure_reason']}", metadata,
            )
        metadata["per_frame_diagnostics"].append(diagnostic)

    metadata["peak_after"] = float(np.max(np.abs(marked)))
    return EmbedResult(True, marked, None, "Watermark embedding completed", metadata)


@dataclass(frozen=True)
class ExtractResult:
    ok: bool
    payload_hex: str | None
    error_code: str | None
    message: str
    blocks: tuple[PayloadBlockResult, ...]
    metadata: dict


def extract_watermark(audio, sample_rate, config, *, reframe=None):
    """Extract complete blocks from sample zero, optionally mapping known scaling.

    No host audio, payload truth or embedding metadata is used. Synchronization
    counts are unknown (None) until all required frame decisions are available.
    A frame failure aborts extraction without assigning a bit to that frame.
    """
    metadata = {
        "extracted_bits": 0,
        "valid_blocks": None,
        "invalid_blocks": None,
        "sync_success_rate": None,
        "per_block_diagnostics": [],
    }
    try:
        if not isinstance(config, WatermarkConfig) or config.payload_bits != 32:
            raise ValueError("extraction requires WatermarkConfig with payload_bits=32")
        if not isinstance(audio, np.ndarray):
            raise ValueError("audio must be a NumPy ndarray")
        if audio.ndim != 2 or audio.shape[1] != 2 or audio.shape[0] == 0:
            raise ValueError("audio must be nonempty with shape (samples, 2)")
        if audio.dtype != np.dtype(np.float64):
            raise ValueError("audio dtype must be float64")
        if not np.all(np.isfinite(audio)):
            raise ValueError("audio must contain only finite samples")
        length = config.frame_length(sample_rate)
        if sample_rate % config.embed_rate_bps != 0:
            raise ValueError("sample_rate must be divisible by embed_rate_bps")
        metadata.update(
            sample_rate=sample_rate,
            embed_rate_bps=config.embed_rate_bps,
            gamma=config.gamma,
            frame_length=length,
            coefficient_count=config.coefficient_count(sample_rate),
            block_length=config.block_length,
            decision_threshold=config.decision_threshold,
        )
        plan = None
        metadata["framing_mode"] = "fixed" if reframe is None else "controlled_reframe"
        if reframe is None:
            capacity = calculate_capacity(len(audio), sample_rate, config)
        else:
            plan = build_reframe_plan(len(audio), sample_rate, config, reframe)
            capacity = plan.capacity
            metadata.update(
                original_sample_count=plan.original_sample_count,
                received_sample_count=plan.received_sample_count,
                planning_sample_count=plan.planning_sample_count,
                capacity_is_estimated=plan.capacity_is_estimated,
                scale_numerator=plan.scale_numerator,
                scale_denominator=plan.scale_denominator,
                scale_source="original_sample_count" if not plan.capacity_is_estimated else "length_scale",
                boundary_rounding="nearest_half_up",
                original_frame_length=length,
                frame_length=None,
                coefficient_count=None,
                frame_boundaries=plan.boundaries,
                frame_lengths=plan.frame_lengths,
                coefficient_counts=plan.coefficient_counts,
            )
    except InsufficientCapacityError as exc:
        metadata.update(asdict(exc.capacity))
        metadata["total_blocks"] = 0
        return ExtractResult(False, None, "INSUFFICIENT_CAPACITY", str(exc), (), metadata)
    except (TypeError, ValueError) as exc:
        return ExtractResult(False, None, "INVALID_ARGUMENT", str(exc), (), metadata)

    metadata.update(
        total_frames=capacity.total_frames,
        total_blocks=capacity.repeat_count,
        unused_frames=capacity.unused_frames,
        tail_samples=capacity.tail_samples,
    )
    if plan is not None:
        # Existing unused_frames/tail_samples describe the source planning grid.
        metadata["source_unused_frames"] = capacity.unused_frames
        metadata["source_tail_samples"] = capacity.tail_samples
        metadata["received_unprocessed_samples"] = len(audio) - plan.boundaries[-1]
    bits = np.empty(capacity.embedded_bits, dtype=np.uint8)
    for index in range(capacity.embedded_bits):
        if plan is None:
            start, end = index * length, (index + 1) * length
        else:
            start, end = plan.boundaries[index:index + 2]
        try:
            rho = float(calculate_lcbc(audio[start:end, 0], audio[start:end, 1], config.gamma))
            if not np.isfinite(rho):
                raise ValueError("LCBC is not finite")
            bits[index] = 0 if rho > config.decision_threshold else 1
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            metadata.update(failed_frame_index=index, failure_reason=reason)
            return ExtractResult(
                False, None, "EXTRACTION_FAILED", f"Frame {index} failed: {reason}", (), metadata
            )
        metadata["extracted_bits"] += 1

    try:
        decoded = decode_repeated_watermark(bits, config)
    except Exception as exc:
        return ExtractResult(
            False, None, "DECODE_FAILED", f"{type(exc).__name__}: {exc}", (), metadata
        )
    metadata.update(
        valid_blocks=decoded.valid_blocks,
        invalid_blocks=decoded.invalid_blocks,
        sync_success_rate=decoded.sync_success_rate,
        per_block_diagnostics=[
            {"block_index": index, "sync_ok": block.sync_ok, "reason": block.reason}
            for index, block in enumerate(decoded.blocks)
        ],
    )
    valid_ids = {block.payload_hex for block in decoded.blocks if block.sync_ok}
    if not valid_ids:
        return ExtractResult(
            False, None, "NO_VALID_SYNC", "No block passed synchronization checks", decoded.blocks, metadata
        )
    if len(valid_ids) > 1:
        return ExtractResult(
            False, None, "PAYLOAD_CONFLICT", "Valid blocks contain different copyright IDs", decoded.blocks, metadata
        )
    return ExtractResult(
        True, valid_ids.pop(), None, "Copyright ID recovered from synchronized blocks", decoded.blocks, metadata
    )
