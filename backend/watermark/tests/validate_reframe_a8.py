"""Single-source real extraction comparison; run with documented PYTHONPATH."""

from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import scipy
from scipy.signal import resample
import soundfile as sf

from config import WatermarkConfig
from engine import extract_watermark
from framing import ReframeContext, build_reframe_plan


ROOT = Path(__file__).resolve().parents[3]
ORIGINAL = ROOT / "backend/data/test.wav"
MARKED = ROOT / "backend/output/watermarked_engine_a9.wav"
OUTPUT_DIR = ROOT / "backend/output/reframe_a8_validation"


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_condition(audio, sample_rate, config, original_count):
    """Only received samples, explicit source count and config reach extraction."""
    results = {}
    for mode in ("fixed", "controlled_reframe"):
        if mode == "fixed":
            result = extract_watermark(audio, sample_rate, config)
        else:
            result = extract_watermark(
                audio, sample_rate, config,
                reframe=ReframeContext(original_sample_count=original_count),
            )
        results[mode] = asdict(result)
    return results


def run(report):
    config = WatermarkConfig()
    info = sf.info(ORIGINAL)
    marked_info = sf.info(MARKED)
    if (info.samplerate != 44100 or info.channels != 2 or info.frames != 563712
            or marked_info.samplerate != info.samplerate or marked_info.channels != 2
            or marked_info.frames != info.frames):
        raise ValueError("Expected matching 44100 Hz stereo source and marked files of 563712 samples")
    audio, sample_rate = sf.read(MARKED, dtype="float64")
    if not np.all(np.isfinite(audio)):
        raise ValueError("Nonfinite input audio")
    report.update(
        config=asdict(config), numpy_version=np.__version__, scipy_version=scipy.__version__,
        soundfile_version=sf.__version__, original_sample_count=info.frames,
        marked_subtype=marked_info.subtype, sample_rate=sample_rate,
        method="scipy.signal.resample, Fourier method, axis=0, window=None, same processing for both channels",
        limitations="Changes pitch as well as duration at unchanged 44100 Hz; not pitch-preserving time stretching",
        generated_wav_subtype="DOUBLE (avoid adding PCM16 quantization to the resampling comparison)",
        conditions=[],
    )
    for label, numerator in (("no_attack", 10), ("length_90_percent", 9), ("length_110_percent", 11)):
        count = (len(audio) * numerator + 5) // 10
        if numerator == 10:
            received = audio
            path = MARKED
        else:
            attacked = resample(audio, count, axis=0, window=None)
            if attacked.shape != (count, 2) or not np.all(np.isfinite(attacked)):
                raise ValueError(f"Invalid resampling output for {label}")
            path = OUTPUT_DIR / f"{label}.wav"
            with path.open("xb") as stream:
                sf.write(stream, attacked, sample_rate, format="WAV", subtype="DOUBLE")
            received, received_rate = sf.read(path, dtype="float64")
            if received_rate != sample_rate or received.shape != attacked.shape:
                raise ValueError("Resampled WAV readback shape/rate mismatch")
            if not np.array_equal(received, attacked):
                raise ValueError("DOUBLE WAV readback changed resampled values")
        original_received = received.copy()
        plan = build_reframe_plan(len(received), sample_rate, config,
                                  ReframeContext(original_sample_count=info.frames))
        ratio = Fraction(len(received), info.frames)
        max_boundary_error = max(
            abs(Fraction(boundary) - index * config.frame_length(sample_rate) * ratio)
            for index, boundary in enumerate(plan.boundaries)
        )
        condition = dict(
            condition=label, requested_length_ratio=numerator / 10,
            received_samples=len(received), actual_length_ratio=float(ratio),
            file=str(path.relative_to(ROOT)), peak=float(np.max(np.abs(received))),
            controlled_frame_length_min=min(plan.frame_lengths),
            controlled_frame_length_max=max(plan.frame_lengths),
            controlled_first_boundaries=plan.boundaries[:5],
            controlled_last_boundary=plan.boundaries[-1],
            max_boundary_rounding_error_samples=float(max_boundary_error),
        )
        condition["results"] = decode_condition(received, sample_rate, config, info.frames)
        if not np.array_equal(received, original_received):
            raise RuntimeError("Extraction changed received input")
        report["conditions"].append(condition)

    # Truth is used only after all extraction calls, for reporting correctness.
    expected = "A1B2C3D4"
    report["expected_payload_for_evaluation_only"] = expected
    for condition in report["conditions"]:
        for mode, result in condition["results"].items():
            result["id_matches_expected"] = result["payload_hex"] == expected and result["ok"]
            result["correct_payload_blocks"] = sum(
                block["sync_ok"] and block["payload_hex"] == expected for block in result["blocks"]
            )
            meta = result["metadata"]
            print(json.dumps(dict(
                condition=condition["condition"], received_samples=condition["received_samples"],
                actual_ratio=condition["actual_length_ratio"], mode=mode,
                total_blocks=meta.get("total_blocks"), valid_blocks=meta.get("valid_blocks"),
                sync_rate=meta.get("sync_success_rate"), payload_hex=result["payload_hex"],
                id_correct=result["id_matches_expected"], error_code=result["error_code"],
                message=result["message"],
            ), ensure_ascii=False), flush=True)
    report["ber"] = None
    report["lc_bc_threshold_crossing_analysis"] = "Not available: engine exposes no per-frame LCBC or full extracted bits"
    report["completed"] = True


def main():
    OUTPUT_DIR.mkdir(exist_ok=False)
    report = {"completed": False}
    before = {}
    try:
        before = {str(path.relative_to(ROOT)): file_hash(path) for path in (ORIGINAL, MARKED)}
        report["source_hashes_before"] = before
        run(report)
    except Exception as exc:
        report["exception"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print(report["exception"], file=sys.stderr)
    after = {name: file_hash(ROOT / name) for name in before}
    report["source_hashes_after"] = after
    report["sources_unchanged"] = before == after
    report_path = OUTPUT_DIR / "comparison.json"
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Report: {report_path}", flush=True)
    return 0 if report["completed"] and report["sources_unchanged"] else 1


if __name__ == "__main__":
    sys.exit(main())
