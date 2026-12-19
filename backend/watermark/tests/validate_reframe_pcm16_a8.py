"""Compare existing DOUBLE results with PCM16 readback for two resamplings."""

from dataclasses import asdict
import json
import sys
import traceback

import numpy as np
import scipy
from scipy.signal import resample
import soundfile as sf

from config import WatermarkConfig
from validate_reframe_a8 import ROOT, ORIGINAL, MARKED, OUTPUT_DIR, file_hash, decode_condition


REPORT = OUTPUT_DIR / "comparison_pcm16.json"
CONDITIONS = (("length_90_percent", 9), ("length_110_percent", 11))


def run(report):
    config = WatermarkConfig()
    audio, sample_rate = sf.read(MARKED, dtype="float64")
    if sample_rate != 44100 or audio.shape != (563712, 2) or not np.all(np.isfinite(audio)):
        raise ValueError("Expected finite 44100 Hz stereo marked audio with 563712 samples")
    previous = json.loads((OUTPUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    if not previous["completed"] or previous["config"] != asdict(config):
        raise ValueError("Existing DOUBLE comparison is incomplete or uses a different config")
    if previous["source_hashes_before"][str(MARKED.relative_to(ROOT))] != file_hash(MARKED):
        raise ValueError("Marked input differs from the earlier DOUBLE experiment")
    double_conditions = {item["condition"]: item for item in previous["conditions"]}
    report.update(config=asdict(config), sample_rate=sample_rate, original_sample_count=len(audio),
                  numpy_version=np.__version__, scipy_version=scipy.__version__,
                  soundfile_version=sf.__version__,
                  method="scipy.signal.resample, Fourier, axis=0, window=None; unchanged 44100 Hz",
                  limitation="Changes pitch and duration; not pitch-preserving time stretching", conditions=[])
    for label, numerator in CONDITIONS:
        count = (len(audio) * numerator + 5) // 10
        attacked = resample(audio, count, axis=0, window=None)
        if attacked.shape != (count, 2) or not np.all(np.isfinite(attacked)):
            raise ValueError(f"Invalid resampling output for {label}")
        double, double_rate = sf.read(OUTPUT_DIR / f"{label}.wav", dtype="float64")
        if double_rate != sample_rate or not np.array_equal(double, attacked):
            raise ValueError("Regenerated resampling differs from existing DOUBLE audio")
        minimum, maximum = float(attacked.min()), float(attacked.max())
        safe = minimum >= -1.0 and maximum <= 32767 / 32768
        condition = dict(condition=label, received_samples=count, actual_length_ratio=count/len(audio),
                         regenerated_matches_double=True, minimum_before_save=minimum,
                         maximum_before_save=maximum, peak_before_save=float(np.max(np.abs(attacked))),
                         pcm16_safe=safe, double_results=double_conditions[label]["results"])
        report["conditions"].append(condition)
        if not safe:
            raise ValueError(f"{label} exceeds PCM16 range; refusing to clip or normalize")
        path = OUTPUT_DIR / f"{label}_pcm16.wav"
        with path.open("xb") as stream:
            sf.write(stream, attacked, sample_rate, format="WAV", subtype="PCM_16")
        received, rate = sf.read(path, dtype="float64")
        info = sf.info(path)
        if (rate != sample_rate or received.shape != attacked.shape or info.channels != 2
                or info.subtype != "PCM_16" or not np.all(np.isfinite(received))):
            raise ValueError("PCM16 readback validation failed")
        error = received - attacked
        condition.update(
            file=str(path.relative_to(ROOT)), subtype=info.subtype, channels=info.channels,
            sample_rate=rate, samples_per_channel=info.frames,
            peak_after_readback=float(np.max(np.abs(received))),
            max_abs_quantization_error=float(np.max(np.abs(error))),
            rms_quantization_error=float(np.sqrt(np.mean(error**2))),
            pcm16_results=decode_condition(received, rate, config, len(audio)),
        )
    # The expected ID is used only for evaluating already completed extraction.
    expected = "A1B2C3D4"
    report["expected_id_for_evaluation_only"] = expected
    for condition in report["conditions"]:
        for format_name in ("double_results", "pcm16_results"):
            for mode, result in condition[format_name].items():
                correct = result["ok"] and result["payload_hex"] == expected
                meta = result["metadata"]
                result["id_matches_expected"] = correct
                print(json.dumps(dict(condition=condition["condition"], format=format_name,
                                      mode=mode, valid_blocks=meta.get("valid_blocks"),
                                      total_blocks=meta.get("total_blocks"),
                                      sync_rate=meta.get("sync_success_rate"),
                                      payload_hex=result["payload_hex"], id_correct=correct,
                                      error_code=result["error_code"], message=result["message"])), flush=True)
    report["ber"] = None
    report["lc_bc_analysis"] = "No per-frame LCBC in current extraction diagnostics; no threshold-crossing claim"
    report["completed"] = True


def main():
    targets = [REPORT, *(OUTPUT_DIR / f"{label}_pcm16.wav" for label, _ in CONDITIONS)]
    if any(path.exists() for path in targets):
        raise FileExistsError("PCM16 validation output already exists; preserve prior results")
    protected = [ORIGINAL, MARKED, OUTPUT_DIR / "comparison.json",
                 *(OUTPUT_DIR / f"{label}.wav" for label, _ in CONDITIONS)]
    before = {str(path.relative_to(ROOT)): file_hash(path) for path in protected}
    report = {"completed": False, "protected_hashes_before": before}
    try:
        run(report)
    except Exception as exc:
        report["exception"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print(report["exception"], file=sys.stderr)
    after = {name: file_hash(ROOT / name) for name in before}
    report["protected_hashes_after"] = after
    report["protected_files_unchanged"] = before == after
    with REPORT.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Report: {REPORT}")
    return 0 if report["completed"] and report["protected_files_unchanged"] else 1


if __name__ == "__main__":
    sys.exit(main())
