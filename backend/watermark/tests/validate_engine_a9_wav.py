"""Manual single-WAV validation with real engines; run explicitly, not unittest discovery."""

from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import scipy
import soundfile as sf

from config import WatermarkConfig, calculate_capacity
from engine import embed_watermark, extract_watermark


ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "backend/data/test.wav"
OUTPUT = ROOT / "backend/output/watermarked_engine_a9.wav"
REPORT = ROOT / "backend/output/engine_a9_validation.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(report):
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("A9 output or report already exists; preserve previous results")
    config = WatermarkConfig()
    payload_hex = "A1B2C3D4"
    report.update(config=asdict(config), expected_payload=payload_hex,
                  numpy_version=np.__version__, scipy_version=scipy.__version__,
                  soundfile_version=sf.__version__)
    info = sf.info(INPUT)
    audio, sample_rate = sf.read(INPUT, dtype="float64")
    if audio.ndim != 2 or audio.shape[1] != 2 or sample_rate != 44100:
        raise ValueError("Expected 44100 Hz stereo input")
    if not len(audio) or not np.all(np.isfinite(audio)):
        raise ValueError("Input must be nonempty and finite")
    original = audio.copy()
    report["input"] = dict(sample_rate=sample_rate, channels=audio.shape[1],
                           samples_per_channel=len(audio), duration_seconds=len(audio)/sample_rate,
                           subtype=info.subtype, dtype=str(audio.dtype),
                           peak=float(np.max(np.abs(audio))))
    report["capacity"] = asdict(calculate_capacity(len(audio), sample_rate, config))
    print("INPUT", json.dumps(report["input"]), flush=True)
    print("CAPACITY", json.dumps(report["capacity"]), flush=True)

    embedded = embed_watermark(audio, sample_rate, payload_hex, config)
    report["embedding"] = dict(ok=embedded.ok, error_code=embedded.error_code,
                               message=embedded.message, metadata=embedded.metadata)
    report["input_array_unchanged"] = bool(np.array_equal(audio, original))
    if not report["input_array_unchanged"]:
        raise RuntimeError("Embedding modified the input array")
    if not embedded.ok:
        raise RuntimeError(f"Embedding failed: {embedded.error_code}: {embedded.message}")

    marked = embedded.audio
    if (marked.shape != original.shape or marked.dtype != np.float64
            or not np.all(np.isfinite(marked))):
        raise ValueError("Output shape, dtype or finite-value check failed")
    minimum, maximum = float(marked.min()), float(marked.max())
    pcm_max = 32767 / 32768
    report["save_checks"] = dict(minimum=minimum, maximum=maximum,
                                 peak=float(np.max(np.abs(marked))),
                                 pcm16_min=-1.0, pcm16_max=pcm_max,
                                 safe=minimum >= -1.0 and maximum <= pcm_max)
    if not report["save_checks"]["safe"]:
        raise ValueError("PCM16 bounds exceeded; saving could clip")
    start_unused = embedded.metadata["embedded_bits"] * config.frame_length(sample_rate)
    report["unused_audio_unchanged"] = bool(np.array_equal(marked[start_unused:], original[start_unused:]))
    if not report["unused_audio_unchanged"]:
        raise RuntimeError("Unused input samples changed before saving")
    diagnostics = embedded.metadata["per_frame_diagnostics"]
    zero = [frame for frame in diagnostics if frame["embedded_bit"] == 0]
    one = [frame for frame in diagnostics if frame["embedded_bit"] == 1]
    swaps = [frame["swap_count"] for frame in one]
    report["algorithm_summary"] = dict(
        bit_zero_count=len(zero), bit_one_count=len(one),
        alpha_distribution=dict(Counter(str(frame["alpha"]) for frame in zero)),
        swaps_total=sum(swaps), swaps_min=min(swaps, default=None),
        swaps_max=max(swaps, default=None), swap_distribution=dict(Counter(map(str, swaps))),
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("xb") as stream:
        sf.write(stream, marked, sample_rate, format="WAV", subtype="PCM_16")
    received, received_rate = sf.read(OUTPUT, dtype="float64")
    saved_info = sf.info(OUTPUT)
    if (received.shape != audio.shape or received_rate != sample_rate
            or saved_info.subtype != "PCM_16" or not np.all(np.isfinite(received))):
        raise ValueError("Saved WAV readback checks failed")
    report["readback"] = dict(sample_rate=received_rate, shape=list(received.shape),
                              subtype=saved_info.subtype, peak=float(np.max(np.abs(received))),
                              max_quantization_error=float(np.max(np.abs(received-marked))))

    # This invocation receives only the disk-read audio, its rate and config.
    extracted = extract_watermark(received, received_rate, config)
    report["extraction"] = asdict(extracted)
    report["payload_matches_expected"] = extracted.ok and extracted.payload_hex == payload_hex
    report["ber"] = None
    report["ber_reason"] = "Engine does not expose the complete extracted bitstream; no 64-bit BER claimed"
    if not extracted.ok:
        raise RuntimeError(f"Extraction failed: {extracted.error_code}: {extracted.message}")
    if not report["payload_matches_expected"]:
        raise RuntimeError("Recovered copyright ID differs from expected ID")
    report["ok"] = True


def main():
    # No writes to source audio; refuse to replace any previous result.
    if OUTPUT.exists() or REPORT.exists():
        raise FileExistsError("A9 output or report already exists")
    report = {"ok": False, "scope": "One WAV, 10 bps, no attacks, known frame alignment"}
    before_hash = sha256(INPUT)
    report["input_sha256_before"] = before_hash
    try:
        validate(report)
    except Exception as exc:
        report["failure"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    report["input_sha256_after"] = sha256(INPUT)
    if before_hash != report["input_sha256_after"]:
        report["ok"] = False
        report["failure"] = "Original input file hash changed"
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    summary = {
        "ok": report["ok"],
        "failure": report.get("failure"),
        "algorithm_summary": report.get("algorithm_summary"),
        "save_checks": report.get("save_checks"),
        "readback": report.get("readback"),
        "extraction": report.get("extraction"),
        "payload_matches_expected": report.get("payload_matches_expected"),
        "report_path": str(REPORT),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
