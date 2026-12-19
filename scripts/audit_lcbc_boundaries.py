"""Audit the G2 PCM16 pair and test optional, host-assisted click suppression.

Run with the project Python: python scripts/audit_lcbc_boundaries.py
Each run writes into a new timestamped directory under backend/output.
"""

from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import resample
import soundfile as sf

from generate_lcbc_demo_audio import EXAMPLE_DIR, PAYLOAD, ROOT, write_pcm16
from backend.service.boundary_smoothing import smooth_embedding_boundaries
from config import WatermarkConfig
from engine import embed_watermark, extract_watermark
from framing import ReframeContext
from lcbc import calculate_lcbc


def rms(audio):
    return float(np.sqrt(np.mean(audio ** 2)))


def jump(audio):
    return np.max(np.abs(np.diff(audio, axis=0)), axis=1)


def quantiles(values):
    return dict(zip(("median", "p95", "p99", "max"), np.quantile(values, [.5, .95, .99, 1]).tolist()))


def measure(host, audio, boundaries):
    error = audio - host
    stop = boundaries[-1]
    nearby = (boundaries[:, None] + np.r_[np.arange(-132, 0), np.arange(1, 133)]).ravel()
    signals = {}
    for label, signal in (("input", host), ("output", audio), ("error", error)):
        steps = jump(signal)
        signals[label] = {"boundary": quantiles(steps[boundaries - 1]),
                          "nearby_non_boundary": quantiles(steps[nearby - 1])}
    error_steps = jump(error)
    regions = {}
    for label, segment in (("full", slice(None)), ("embedded", slice(0, stop)), ("tail", slice(stop, None))):
        noise = rms(error[segment])
        regions[label] = {"error_rms": noise, "error_peak": float(np.max(np.abs(error[segment]))),
                          "snr_db": float(20 * np.log10(rms(host[segment]) / noise)) if noise else None}
    return {"jumps": signals, "regions": regions, "peak": float(np.max(np.abs(audio))),
            "boundary_count_above_nearby_error_p99": int(np.count_nonzero(
                error_steps[boundaries - 1] > signals["error"]["nearby_non_boundary"]["p99"]))}


def extract(audio, rate, config, **kwargs):
    result = extract_watermark(audio, rate, config, **kwargs)
    meta = result.metadata
    return {"ok": result.ok and result.payload_hex == PAYLOAD,
            "payload_hex": result.payload_hex, "error_code": result.error_code, "message": result.message,
            "valid_blocks": meta.get("valid_blocks"), "total_blocks": meta.get("total_blocks"),
            "sync_rate": meta.get("sync_success_rate"),
            "blocks": [{"sync_ok": block.sync_ok, "id": block.payload_hex} for block in result.blocks]}


def frame_lcbc(audio, config, boundaries):
    return np.array([calculate_lcbc(audio[start:end, 0], audio[start:end, 1], config.gamma)
                     for start, end in zip(np.r_[0, boundaries[:-1]], boundaries)])


def compare_lcbc(baseline, measured, config):
    difference = measured - baseline
    return {"min": float(measured.min()), "max": float(measured.max()),
            "nonfinite_count": int(np.count_nonzero(~np.isfinite(measured))),
            "median_abs_change": float(np.median(np.abs(difference))),
            "max_abs_change": float(np.max(np.abs(difference))),
            "threshold_flips": int(np.count_nonzero(
                (baseline > config.decision_threshold) != (measured > config.decision_threshold)))}


def save_readback(path, audio, rate):
    write_pcm16(path, audio)
    result, read_rate = sf.read(path, dtype="float64")
    if read_rate != rate or result.shape != audio.shape or sf.info(path).subtype != "PCM_16":
        raise ValueError(f"Unexpected PCM16 readback: {path}")
    return result


def plot(output, host, baseline, candidate, rate, boundaries):
    error = baseline - host
    worst = np.argmax(jump(error)[boundaries - 1])
    boundary = boundaries[worst]
    channel = np.argmax(np.abs(error[boundary] - error[boundary - 1]))
    window = slice(boundary - 220, boundary + 220)
    local_time = (np.arange(window.start, window.stop) - boundary) * 1000 / rate
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), layout="constrained")
    time = np.arange(len(host)) / rate
    for signal, label in ((error, "As embedded"), (candidate - host, "Smoothed")):
        axes[0].plot(time[::12], signal[::12, channel], alpha=.65, label=label, linewidth=.65)
    axes[0].axvline(boundaries[-1] / rate, linestyle="--", color="black", label="End of embedding")
    axes[0].set(xlabel="Seconds", ylabel="Error amplitude", title="Error across the track")
    for signal, label in ((host, "Original"), (baseline, "As embedded"), (candidate, "Smoothed")):
        axes[1].plot(local_time, signal[window, channel], label=label)
    axes[1].axvline(0, linestyle="--", color="black", linewidth=1)
    axes[1].set(xlabel="Milliseconds from boundary", ylabel="Amplitude",
                title=f"Worst added jump at {boundary / rate:.1f} s, channel {channel + 1}")
    for signal, label in ((error, "As embedded"), (candidate - host, "Smoothed")):
        axes[2].plot(boundaries / rate, jump(signal)[boundaries - 1], ".", label=label)
    axes[2].set(xlabel="Seconds", ylabel="Absolute error jump", title="All embedded frame boundaries")
    for axis in axes:
        axis.legend()
    fig.savefig(output / "boundary_comparison.png", dpi=150)
    plt.close(fig)


def main():
    output = ROOT / "backend" / "output" / f"g3-1-boundaries-{datetime.now():%Y%m%d-%H%M%S}"
    output.mkdir(parents=True)
    host, rate = sf.read(EXAMPLE_DIR / "input.wav", dtype="float64")
    baseline, marked_rate = sf.read(EXAMPLE_DIR / "marked_baseline.wav", dtype="float64")
    if host.shape != baseline.shape or host.shape[1] != 2 or rate != marked_rate:
        raise ValueError("Original and marked audio must share sample rate, length and stereo layout")
    config = WatermarkConfig()
    length = config.frame_length(rate)
    embedded = (len(host) // length // config.block_length) * config.block_length
    boundaries = np.arange(1, embedded + 1) * length
    baseline_lcbc = frame_lcbc(baseline, config, boundaries)
    report = {"sample_rate": rate, "samples": len(host), "embedded_end": int(boundaries[-1]),
              "baseline": measure(host, baseline, boundaries), "candidates": {}}
    report["baseline"]["extraction"] = extract(baseline, rate, config)
    report["baseline"]["lcbc"] = compare_lcbc(baseline_lcbc, baseline_lcbc, config)
    selected = None
    for ms in (1, 2, 3):
        path = output / f"marked_smooth_{ms}ms.wav"
        audio = save_readback(path, smooth_embedding_boundaries(host, baseline, boundaries, rate,
                                                               milliseconds=ms), rate)
        result = measure(host, audio, boundaries)
        result["extraction"] = extract(audio, rate, config)
        result["lcbc"] = compare_lcbc(baseline_lcbc, frame_lcbc(audio, config, boundaries), config)
        report["candidates"][f"{ms}ms"] = result
        if selected is None and result["extraction"]["ok"] and not result["lcbc"]["threshold_flips"]:
            selected = ms, audio

    if selected:
        ms, audio = selected
        report["selected_ms_for_regression"] = ms
        plot(output, host, baseline, audio, rate, boundaries)
        faster = replace(config, embed_rate_bps=20)
        embedded_20 = embed_watermark(host, rate, PAYLOAD, faster)
        if embedded_20.ok:
            raw = save_readback(output / "marked_20bps_baseline.wav", embedded_20.audio, rate)
            frames = np.arange(1, embedded_20.metadata["embedded_bits"] + 1) * faster.frame_length(rate)
            processed = save_readback(output / f"marked_20bps_smooth_{ms}ms.wav",
                                      smooth_embedding_boundaries(host, raw, frames, rate, milliseconds=ms), rate)
            report["20bps"] = {"baseline": extract(raw, rate, faster), "smoothed": extract(processed, rate, faster)}
        else:
            report["20bps"] = {"embedding_error": embedded_20.message}
        report["fourier_resample"] = {}
        reframe = ReframeContext(original_sample_count=len(host))
        for percent in (90, 110):
            for label, source in (("baseline", baseline), ("smoothed", audio)):
                attacked = resample(source, round(len(source) * percent / 100), axis=0)
                received = save_readback(output / f"{label}_{percent}pct.wav", attacked, rate)
                report["fourier_resample"][f"{percent}_{label}"] = {
                    "fixed": extract(received, rate, config),
                    "controlled": extract(received, rate, config, reframe=reframe),
                }
    with (output / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(output)


if __name__ == "__main__":
    main()
