# -*- coding: utf-8 -*-
"""Phase-2 diagnosis for the speaker-anonymization spectral-envelope warp.

This script is intentionally self-contained for the WORLD pipeline:
it loads audio with soundfile (librosa.load triggers slow numba JIT in this
environment) and reuses the pure numpy/parselmouth/pyworld helpers from
anonymize.py.  It does not modify the production algorithm.

Outputs are written to ./phase2_diagnosis_results/ and the run never
overwrites the original audio or previous experiment outputs.
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import parselmouth
import soundfile as sf
import pyworld as pw
import scipy.signal as sig

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import anonymize as A  # noqa: E402


INPUT = ROOT / "public" / "samples" / "speaker_anonymization" / "input.wav"
OUT_DIR = ROOT / "phase2_diagnosis_results"
CACHE = OUT_DIR / "cache"
AUDIO_DIR = OUT_DIR / "audio"
FIG_DIR = OUT_DIR / "figures"
LOG_PATH = OUT_DIR / "run.log"
RESULTS_JSON = OUT_DIR / "results.json"

FRAME_PERIOD = 5.0
TIME_STEP = 0.01
PITCH_FLOOR = 30.0
PITCH_CEILING = 600.0
OCTAVE_JUMP_COST = 0.35
MAX_FORMANT = {"male": 5000.0, "female": 5500.0}

ALPHAS = [1.0, 0.5]
GENDER = "male"


def ensure_dirs():
    for path in (OUT_DIR, CACHE, AUDIO_DIR, FIG_DIR):
        path.mkdir(parents=True, exist_ok=True)


def log(msg):
    line = time.strftime("[%Y-%m-%d %H:%M:%S] ") + str(msg)
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_mono(path):
    y, sr = sf.read(str(path), dtype="float64")
    if y.ndim > 1:
        y = y.mean(axis=1)
    return np.ascontiguousarray(y, dtype=np.float64), int(sr)


def world_analysis(y, sr, gender, cache_path, pitch_range=None):
    """harvest/cheaptrick/d4c once and cache the arrays (resume-safe)."""
    if cache_path.exists():
        log("cache hit for WORLD analysis: %s" % cache_path.name)
        data = np.load(cache_path)
        return data["f0"], data["t"], data["sp"], data["ap"]
    if pitch_range is None:
        f0_floor, f0_ceil = A._PITCH_RANGE[gender]
    else:
        f0_floor, f0_ceil = pitch_range
    f0, t = pw.harvest(
        y, sr, f0_floor=f0_floor, f0_ceil=f0_ceil, frame_period=FRAME_PERIOD
    )
    sp = pw.cheaptrick(y, f0, t, sr)
    ap = pw.d4c(y, f0, t, sr)
    np.savez_compressed(cache_path, f0=f0, t=t, sp=sp, ap=ap)
    return f0, t, sp, ap


def synthesize_world(y, sr, alpha, gender):
    """Exact WORLD path from anonymize.py, minus librosa.load."""
    sound = parselmouth.Sound(y, sampling_frequency=sr)
    f0_times, f0 = A._extract_f0(sound, gender)
    return A._reconstruct_with_pyworld(y, sr, alpha, gender, f0_times, f0)


def sp_to_db(sp):
    return 10.0 * np.log10(np.maximum(sp, 1e-12))


def bin_hz_for(sp, sr):
    n = sp.shape[1]
    return sr / (2.0 * (n - 1))


def detect_peaks(
    db_row, sr, min_hz=60.0, max_hz=4500.0, distance_hz=80.0, prominence=2.0
):
    n = len(db_row)
    if not np.all(np.isfinite(db_row)):
        return np.array([], dtype=np.float64)
    bhz = sr / (2.0 * (n - 1))
    distance = max(1, int(round(distance_hz / bhz)))
    peaks, _props = sig.find_peaks(db_row, distance=distance, prominence=prominence)
    freqs = peaks * bhz
    keep = (freqs >= min_hz) & (freqs <= max_hz)
    return freqs[keep]


def frame_rms(y, sr, times, window=0.025):
    half = max(1, int(round(sr * window / 2.0)))
    idx = np.clip(np.rint(np.asarray(times) * sr).astype(np.int64), 0, len(y) - 1)
    out = np.empty(idx.shape, dtype=np.float64)
    for i, center in enumerate(idx):
        lo = max(0, center - half)
        hi = min(len(y), center + half)
        seg = y[lo:hi]
        out[i] = float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0
    return out


def formant_analysis(path, gender):
    y, sr = load_mono(path)
    sound = parselmouth.Sound(y, sampling_frequency=sr)
    pitch = sound.to_pitch_ac(
        time_step=TIME_STEP,
        pitch_floor=PITCH_FLOOR,
        pitch_ceiling=PITCH_CEILING,
        octave_jump_cost=OCTAVE_JUMP_COST,
    )
    formant = sound.to_formant_burg(
        time_step=TIME_STEP,
        max_number_of_formants=5,
        maximum_formant=MAX_FORMANT[gender],
    )
    times = np.asarray(formant.xs(), dtype=np.float64)
    values = {}
    for number in (1, 2, 3, 4, 5):
        vals = np.array(
            [formant.get_value_at_time(number, t) for t in times], dtype=np.float64
        )
        vals[~np.isfinite(vals)] = np.nan
        vals[vals <= 0.0] = np.nan
        values[number] = vals
    f0 = np.array([pitch.get_value_at_time(t) for t in times], dtype=np.float64)
    voiced = np.isfinite(f0) & (f0 > 0.0)
    rms = frame_rms(y, sr, times)
    return times, values, voiced, rms


def valid_mask(voiced, rms):
    if rms.size == 0:
        return np.zeros_like(voiced, dtype=bool)
    floor = float(np.percentile(rms, 25))
    return voiced & (rms > floor)


def track_stats(values, mask):
    vals = np.asarray(values, dtype=np.float64)[mask]
    vals = vals[np.isfinite(vals) & (vals > 0.0)]
    if vals.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "n": 0}
    return {"mean": float(vals.mean()), "median": float(np.median(vals)), "n": int(vals.size)}


def resample_valid(src_times, src_values, target_times):
    src_times = np.asarray(src_times, dtype=np.float64)
    src_values = np.asarray(src_values, dtype=np.float64)
    target_times = np.asarray(target_times, dtype=np.float64)
    out = np.interp(target_times, src_times, src_values)
    out[(target_times < src_times.min()) | (target_times > src_times.max())] = np.nan
    return out


def aligned_formant(in_times, in_vals, out_times, out_vals, valid_in):
    out_res = resample_valid(out_times, out_vals, in_times)
    mask = valid_in & np.isfinite(in_vals) & np.isfinite(out_res) & (in_vals > 0) & (out_res > 0)
    if mask.sum() == 0:
        return {"n": 0, "ratio_median": float("nan"), "ratio_mean": float("nan"), "mae_hz": float("nan")}
    ratio = out_res[mask] / in_vals[mask]
    mae = float(np.mean(np.abs(out_res[mask] - in_vals[mask])))
    return {
        "n": int(mask.sum()),
        "ratio_median": float(np.median(ratio)),
        "ratio_mean": float(ratio.mean()),
        "mae_hz": mae,
    }


def f0_track(path):
    y, sr = load_mono(path)
    sound = parselmouth.Sound(y, sampling_frequency=sr)
    pitch = sound.to_pitch_ac(
        time_step=TIME_STEP,
        pitch_floor=PITCH_FLOOR,
        pitch_ceiling=PITCH_CEILING,
        octave_jump_cost=OCTAVE_JUMP_COST,
    )
    times = np.asarray(pitch.xs(), dtype=np.float64)
    f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    f0 = np.nan_to_num(f0, nan=0.0, posinf=0.0, neginf=0.0)
    return times, f0


def f0_stats(f0):
    v = np.asarray(f0, dtype=np.float64)
    v = v[np.isfinite(v) & (v > 0.0)]
    if v.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "median": float("nan"), "n": 0}
    return {
        "mean": float(v.mean()),
        "std": float(v.std()),
        "median": float(np.median(v)),
        "n": int(v.size),
    }


def jump_counts(f0):
    v = np.asarray(f0, dtype=np.float64)
    voiced = v > 0.0
    vals = v[voiced]
    if vals.size < 2:
        return {"large_jumps": 0, "octave_jumps": 0}
    ratio = vals[1:] / vals[:-1]
    log2r = np.log2(np.maximum(ratio, 1e-9))
    large = int((np.abs(log2r) > 0.7).sum())
    octave = int(((np.abs(log2r) > 0.85) & (np.abs(log2r) < 1.15)).sum())
    return {"large_jumps": large, "octave_jumps": octave}


def f0_anomaly(f0_in_t, f0_in, f0_out_t, f0_out, alpha):
    """Classify octave doubling/halving on frames voiced in both tracks."""
    common = f0_in_t
    out_res = resample_valid(f0_out_t, f0_out, common)
    in_v = f0_in > 0.0
    out_v = out_res > 0.0
    both = in_v & out_v
    n_both = int(both.sum())
    if n_both == 0:
        return {"n": 0, "octave_up": 0, "octave_down": 0, "correct": 0, "other": 0}
    expected = f0_in[both] * alpha
    ratio = out_res[both] / np.maximum(expected, 1e-9)
    up = int(((ratio >= 1.75) & (ratio <= 2.25)).sum())
    down = int(((ratio >= 0.45) & (ratio <= 0.60)).sum())
    correct = int(((ratio >= 0.75) & (ratio <= 1.33)).sum())
    other = n_both - up - down - correct
    extreme = int((ratio > 1.5).sum())
    return {
        "n": n_both,
        "octave_up": up,
        "octave_down": down,
        "correct": correct,
        "other": other,
        "extreme_up": extreme,
        "ratio_max": float(ratio.max()) if n_both else float("nan"),
    }


def mean_voiced_db(sp, f0_pw):
    voiced = f0_pw > 0.0
    db = sp_to_db(sp)
    return db[voiced].mean(axis=0)


def peak_shift_check(sp, sr, alpha, f0_pw, max_ratio=0.95):
    """Verify whether the warp puts envelope value + local max at alpha*Fk."""
    nyquist = sr / 2.0
    warped = A._warp_spectral_envelope(sp, alpha)
    orig_db = sp_to_db(sp)
    warp_db = sp_to_db(warped)
    bhz = bin_hz_for(sp, sr)
    value_diffs = []
    local_max_frac = []
    local_max_nb_frac = []
    n_peaks = 0
    n_above_cutoff = 0
    n_frames = 0
    for t in range(sp.shape[0]):
        if f0_pw[t] <= 0.0:
            continue
        n_frames += 1
        peaks = detect_peaks(orig_db[t], sr)
        for pk in peaks:
            n_peaks += 1
            if pk > max_ratio * alpha * nyquist:
                n_above_cutoff += 1
                continue
            target = alpha * pk
            ti = int(round(target / bhz))
            oi = int(round(pk / bhz))
            ti = min(max(ti, 1), sp.shape[1] - 2)
            oi = min(max(oi, 1), sp.shape[1] - 2)
            value_diffs.append(float(warp_db[t, ti] - orig_db[t, oi]))
            is_max = warp_db[t, ti] >= warp_db[t, ti - 1] and warp_db[t, ti] >= warp_db[t, ti + 1]
            local_max_frac.append(float(is_max))
            lo = max(1, ti - 1)
            hi = min(sp.shape[1] - 2, ti + 1)
            is_nb = any(
                warp_db[t, j] >= warp_db[t, j - 1] and warp_db[t, j] >= warp_db[t, j + 1]
                for j in range(lo, hi + 1)
            )
            local_max_nb_frac.append(float(is_nb))
    if not value_diffs:
        return {
            "alpha": alpha,
            "frames": n_frames,
            "peaks": n_peaks,
            "peaks_above_cutoff": n_above_cutoff,
            "value_diff_median_db": float("nan"),
            "value_diff_mae_db": float("nan"),
            "local_max_fraction": float("nan"),
            "local_max_fraction_nb1": float("nan"),
        }
    vd = np.array(value_diffs)
    lm = np.array(local_max_frac)
    lmnb = np.array(local_max_nb_frac)
    return {
        "alpha": alpha,
        "frames": n_frames,
        "peaks": n_peaks,
        "peaks_above_cutoff": n_above_cutoff,
        "value_diff_median_db": float(np.median(vd)),
        "value_diff_mae_db": float(np.mean(np.abs(vd))),
        "local_max_fraction": float(lm.mean()),
        "local_max_fraction_nb1": float(lmnb.mean()),
    }


def collect_peak_pairs(sp, sr, alpha, f0_pw):
    """Return (orig_peak_hz, warped_near_hz) pairs for voiced frames."""
    nyquist = sr / 2.0
    warped = A._warp_spectral_envelope(sp, alpha)
    orig_db = sp_to_db(sp)
    warp_db = sp_to_db(warped)
    bhz = bin_hz_for(sp, sr)
    pairs = []
    for t in range(sp.shape[0]):
        if f0_pw[t] <= 0.0:
            continue
        op = detect_peaks(orig_db[t], sr, max_hz=min(3800.0, alpha * nyquist * 0.95))
        wp = detect_peaks(warp_db[t], sr, max_hz=3800.0)
        for pk in op:
            target = alpha * pk
            tol = max(25.0, 0.08 * target)
            if wp.size:
                dist = np.abs(wp - target)
                j = int(np.argmin(dist))
                if dist[j] <= tol:
                    pairs.append((float(pk), float(wp[j])))
    return np.array(pairs, dtype=np.float64).reshape(-1, 2) if pairs else np.zeros((0, 2))


def make_plots(results, input_sp_mean_db, warped_sp_mean_db, output_sp_mean_db, sr):
    nyquist = sr / 2.0
    n = input_sp_mean_db.shape[0]
    freq = np.linspace(0.0, nyquist, n)

    in_f = results["formants"]["input"]["medians"]
    out_f = results["formants"]["alpha_0.5"]["medians"]

    # 1) spectral envelope comparison with formants marked
    plt.figure(figsize=(11, 5.5))
    plt.plot(freq, input_sp_mean_db, label="input SP (WORLD, alpha=1.0)", color="tab:blue", lw=1.6)
    plt.plot(freq, warped_sp_mean_db, label="warped SP array (alpha=0.5)", color="tab:orange", lw=1.4)
    plt.plot(freq, output_sp_mean_db, label="resynthesized output SP (alpha=0.5)", color="tab:green", lw=1.4)
    for i, fv in enumerate(in_f):
        if np.isfinite(fv):
            plt.axvline(fv, color="tab:blue", ls="--", lw=0.9, alpha=0.75)
    for i, fv in enumerate(out_f):
        if np.isfinite(fv):
            plt.axvline(fv, color="tab:red", ls=":", lw=1.1, alpha=0.9)
    plt.xlim(0, 5000)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Spectral envelope (dB, voiced-frame mean)")
    plt.title("Spectral envelope: input vs warped SP vs resynthesized output")
    plt.grid(alpha=0.25)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "sp_envelope_compare.png", dpi=130)
    plt.close()

    # 2) peak position shift
    pairs_05 = np.asarray(results["peaks"]["alpha_0.5"]["pairs"], dtype=np.float64)
    pairs_1 = np.asarray(results["peaks"]["alpha_1.0"]["pairs"], dtype=np.float64)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True, sharey=True)
    for ax, pairs, alpha in ((axes[0], pairs_1, 1.0), (axes[1], pairs_05, 0.5)):
        if pairs.shape[0]:
            ax.scatter(pairs[:, 0], pairs[:, 1], s=5, alpha=0.25, color="tab:blue")
        xs = np.linspace(0, 4000, 100)
        ax.plot(xs, alpha * xs, "r-", lw=1.4, label="target y=%.1f*x" % alpha)
        ax.plot(xs, xs, "k--", lw=0.8, alpha=0.6, label="identity")
        ax.set_xlabel("Original peak frequency (Hz)")
        ax.set_ylabel("Warped peak frequency (Hz)")
        ax.set_title("SP array peak shift, alpha=%.1f" % alpha)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left")
        ax.set_xlim(0, 4000)
        ax.set_ylim(0, 4000)
    fig.suptitle("SP-array peak position mapping (voiced frames)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "sp_peak_shift.png", dpi=130)
    plt.close()

    # 3) F0 tracks
    f0in_t, f0in = results["f0"]["input_track"]["times"], np.array(results["f0"]["input_track"]["f0"])
    f0out_t, f0out = results["f0"]["alpha_0.5_track"]["times"], np.array(results["f0"]["alpha_0.5_track"]["f0"])
    common = np.asarray(f0in_t, dtype=np.float64)
    out_res = resample_valid(np.asarray(f0out_t), f0out, common)
    plt.figure(figsize=(11, 4.6))
    plt.plot(common, f0in, color="tab:blue", lw=1.0, alpha=0.9, label="input F0")
    plt.plot(common, out_res, color="tab:red", lw=1.0, alpha=0.9, label="output F0 (alpha=0.5)")
    expected = np.where(f0in > 0, f0in * 0.5, 0.0)
    plt.plot(common, expected, color="tab:green", lw=1.0, alpha=0.8, ls="--", label="expected input*0.5")
    plt.xlabel("Time (s)")
    plt.ylabel("F0 (Hz)")
    plt.title("F0 trajectory: input vs resynthesized output")
    plt.grid(alpha=0.25)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "f0_tracks.png", dpi=130)
    plt.close()

    # 4) formant ratio box plot
    fr = results["formants"]["alpha_0.5"]["ratios"]
    labels = ["F1", "F2", "F3", "F4", "F5"]
    data = [np.asarray(fr[str(n)], dtype=np.float64) for n in (1, 2, 3, 4, 5)]
    plt.figure(figsize=(8, 5))
    bp = plt.boxplot(data, labels=labels, whis=1.5, showfliers=False)
    plt.axhline(0.5, color="tab:red", ls="--", lw=1.2, label="target ratio = 0.5")
    plt.axhline(1.0, color="tab:blue", ls=":", lw=1.0, label="identity = 1.0")
    plt.ylabel("Per-frame output/input ratio")
    plt.title("Formant scaling ratio (resynthesized output vs input)")
    plt.grid(alpha=0.25, axis="y")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "formant_ratio.png", dpi=130)
    plt.close()


def main():
    ensure_dirs()
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    log("phase2 diagnosis start")
    log("input: %s" % INPUT)
    log("backend: WORLD (pyworld %s)" % getattr(pw, "__version__", "unknown"))

    y, sr = load_mono(INPUT)
    log("loaded input: sr=%d, samples=%d, dur=%.3f s" % (sr, len(y), len(y) / sr))

    f0_pw, t_pw, sp, ap = world_analysis(y, sr, GENDER, CACHE / "input_world.npz")
    log("WORLD analysis: f0=%d frames, sp=%s, ap=%s" % (f0_pw.shape[0], sp.shape, ap.shape))

    results = {
        "meta": {
            "input": str(INPUT),
            "sr": sr,
            "duration_s": round(float(len(y)) / sr, 6),
            "gender": GENDER,
            "alpha": ALPHAS,
            "world_frame_period_ms": FRAME_PERIOD,
            "f0_measure_floor": PITCH_FLOOR,
            "f0_measure_ceiling": PITCH_CEILING,
        },
        "f0": {},
        "formants": {},
        "peaks": {},
    }

    # ---- 1/2/6: SP comparison and peak-position verification ----
    sp_warped = {a: (sp if abs(a - 1.0) < 1e-9 else A._warp_spectral_envelope(sp, a)) for a in ALPHAS}
    results["peaks"] = {}
    for a in ALPHAS:
        chk = peak_shift_check(sp, sr, a, f0_pw)
        pairs = collect_peak_pairs(sp, sr, a, f0_pw)
        chk["pairs"] = pairs.tolist()
        chk["pairs_n"] = int(pairs.shape[0])
        results["peaks"]["alpha_%s" % a] = chk
        log(
            "SP peak check alpha=%.1f: frames=%d peaks=%d above_cutoff=%d value_diff_med=%.3f dB local_max_frac=%.3f"
            % (a, chk["frames"], chk["peaks"], chk["peaks_above_cutoff"], chk["value_diff_median_db"], chk["local_max_fraction"])
        )

    input_sp_mean_db = mean_voiced_db(sp, f0_pw)
    warped_sp_mean_db = mean_voiced_db(sp_warped[0.5], f0_pw)

    # ---- 3/5: synthesize alpha=0.5 and measure formants on real waveforms ----
    out_path = AUDIO_DIR / "alpha_0.5.wav"
    if out_path.exists():
        log("cache hit for alpha=0.5 output wav")
    else:
        t0 = time.perf_counter()
        y_out = synthesize_world(y, sr, 0.5, GENDER)
        sf.write(str(out_path), y_out, sr)
        log("synthesized alpha=0.5 in %.2f s -> %s" % (time.perf_counter() - t0, out_path.name))

    # input reference formants/F0
    in_times, in_vals, in_voiced, in_rms = formant_analysis(INPUT, GENDER)
    in_valid = valid_mask(in_voiced, in_rms)
    f0_in_t, f0_in = f0_track(INPUT)
    f0_in_stats = f0_stats(f0_in)
    jumps_in = jump_counts(f0_in)

    out_times, out_vals, out_voiced, out_rms = formant_analysis(out_path, GENDER)
    out_valid = valid_mask(out_voiced, out_rms)
    f0_out_t, f0_out = f0_track(out_path)
    f0_out_stats = f0_stats(f0_out)
    jumps_out = jump_counts(f0_out)
    anomaly = f0_anomaly(f0_in_t, f0_in, f0_out_t, f0_out, 0.5)

    in_stats = {str(n): track_stats(in_vals[n], in_valid) for n in (1, 2, 3, 4, 5)}
    out_stats = {str(n): track_stats(out_vals[n], out_valid) for n in (1, 2, 3, 4, 5)}
    aligned = {
        str(n): aligned_formant(in_times, in_vals[n], out_times, out_vals[n], in_valid)
        for n in (1, 2, 3, 4, 5)
    }
    # per-frame ratio arrays for the box plot
    ratios = {}
    for n in (1, 2, 3, 4, 5):
        out_res = resample_valid(out_times, out_vals[n], in_times)
        mask = in_valid & np.isfinite(in_vals[n]) & np.isfinite(out_res) & (in_vals[n] > 0) & (out_res > 0)
        ratios[str(n)] = (out_res[mask] / in_vals[n][mask]).tolist()

    results["f0"] = {
        "input_stats": f0_in_stats,
        "alpha_0.5_stats": f0_out_stats,
        "input_jumps": jumps_in,
        "alpha_0.5_jumps": jumps_out,
        "alpha_0.5_anomaly": anomaly,
        "input_track": {"times": f0_in_t.tolist(), "f0": f0_in.tolist()},
        "alpha_0.5_track": {"times": f0_out_t.tolist(), "f0": f0_out.tolist()},
    }
    results["formants"] = {
        "input": {"stats": in_stats, "medians": [in_stats[str(n)]["median"] for n in (1, 2, 3, 4, 5)]},
        "alpha_0.5": {
            "stats": out_stats,
            "medians": [out_stats[str(n)]["median"] for n in (1, 2, 3, 4, 5)],
            "aligned": aligned,
            "ratios": {str(n): ratios[str(n)] for n in (1, 2, 3, 4, 5)},
        },
    }

    log("input F0 stats: %s" % json.dumps(f0_in_stats, ensure_ascii=False))
    log("alpha=0.5 F0 stats: %s" % json.dumps(f0_out_stats, ensure_ascii=False))
    log("alpha=0.5 F0 anomaly: %s" % json.dumps(anomaly, ensure_ascii=False))
    for n in (1, 2, 3, 4, 5):
        log(
            "F%d input med=%.1f (n=%d) | out med=%.1f (n=%d) | aligned ratio med=%.2f mae=%.1f"
            % (
                n,
                in_stats[str(n)]["median"],
                in_stats[str(n)]["n"],
                out_stats[str(n)]["median"],
                out_stats[str(n)]["n"],
                aligned[str(n)]["ratio_median"],
                aligned[str(n)]["mae_hz"],
            )
        )

    # ---- output spectral envelope (WORLD re-analysis of resynthesized wav) ----
    y_out_load, _ = load_mono(out_path)
    # Re-analyse the resynthesized wav with a WIDE pitch range so the low-F0
    # frames are not discarded by the default male floor (75 Hz).
    f0_out_pw, t_out_pw, sp_out, ap_out = world_analysis(
        y_out_load, sr, GENDER, CACHE / "output_world_wide.npz",
        pitch_range=(PITCH_FLOOR, PITCH_CEILING),
    )
    output_sp_mean_db = mean_voiced_db(sp_out, f0_out_pw)

    # save csv tables
    _write_tables(results)
    with open(RESULTS_JSON, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)

    make_plots(results, input_sp_mean_db, warped_sp_mean_db, output_sp_mean_db, sr)
    log("wrote results to %s" % OUT_DIR)
    log("phase2 diagnosis done")


def _write_tables(results):
    in_s = results["formants"]["input"]["stats"]
    out_s = results["formants"]["alpha_0.5"]["stats"]
    al = results["formants"]["alpha_0.5"]["aligned"]
    with open(OUT_DIR / "formants.csv", "w", encoding="utf-8") as fh:
        fh.write("formant,input_mean,input_median,input_valid,out_mean,out_median,out_valid,ratio_median,ratio_mean,mae_hz\n")
        for n in (1, 2, 3, 4, 5):
            k = str(n)
            fh.write(
                "F%d,%.1f,%.1f,%d,%.1f,%.1f,%d,%.3f,%.3f,%.1f\n"
                % (
                    n,
                    in_s[k]["mean"], in_s[k]["median"], in_s[k]["n"],
                    out_s[k]["mean"], out_s[k]["median"], out_s[k]["n"],
                    al[k]["ratio_median"], al[k]["ratio_mean"], al[k]["mae_hz"],
                )
            )

    with open(OUT_DIR / "f0_stats.csv", "w", encoding="utf-8") as fh:
        fh.write("track,mean,std,median,voiced_frames,large_jumps,octave_jumps\n")
        fi = results["f0"]["input_stats"]
        fo = results["f0"]["alpha_0.5_stats"]
        ji = results["f0"]["input_jumps"]
        jo = results["f0"]["alpha_0.5_jumps"]
        fh.write("input,%.1f,%.1f,%.1f,%d,%d,%d\n" % (fi["mean"], fi["std"], fi["median"], fi["n"], ji["large_jumps"], ji["octave_jumps"]))
        fh.write("alpha_0.5,%.1f,%.1f,%.1f,%d,%d,%d\n" % (fo["mean"], fo["std"], fo["median"], fo["n"], jo["large_jumps"], jo["octave_jumps"]))

    anom = results["f0"]["alpha_0.5_anomaly"]
    with open(OUT_DIR / "f0_anomaly.csv", "w", encoding="utf-8") as fh:
        fh.write("metric,value\n")
        fh.write("both_voiced_frames,%d\n" % anom["n"])
        fh.write("octave_up,%d\n" % anom["octave_up"])
        fh.write("octave_down,%d\n" % anom["octave_down"])
        fh.write("correct,%d\n" % anom["correct"])
        fh.write("other,%d\n" % anom["other"])
        fh.write("extreme_up,%d\n" % anom["extreme_up"])
        fh.write("ratio_max,%.3f\n" % anom["ratio_max"])

    with open(OUT_DIR / "peak_shift.csv", "w", encoding="utf-8") as fh:
        fh.write("alpha,frames,peaks,above_cutoff,value_diff_median_db,value_diff_mae_db,local_max_fraction,local_max_fraction_nb1,pairs\n")
        for a in results["peaks"]:
            p = results["peaks"][a]
            fh.write(
                "%s,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%d\n"
                % (a, p["frames"], p["peaks"], p["peaks_above_cutoff"], p["value_diff_median_db"], p["value_diff_mae_db"], p["local_max_fraction"], p["local_max_fraction_nb1"], p["pairs_n"])
            )


if __name__ == "__main__":
    main()
