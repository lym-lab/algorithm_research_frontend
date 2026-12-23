# -*- coding: utf-8 -*-
"""Phase-3 A/B/C anonymization comparison (independent experiment module).

All schemes share the same WORLD analysis/synthesis pipeline:
    harvest(30..600 Hz) -> cheaptrick -> d4c
    F0_synth = F0 * alpha
    transform SP (and AP where applicable) per scheme
    synthesize

Schemes:
    A      : linear frequency-axis warp of SP only (baseline, same as anonymize.py)
    B_keep : linear frequency-axis warp of SP and AP, high tail keeps original AP
    B_one  : linear frequency-axis warp of SP and AP, high tail AP = 1
    C      : formant-anchored monotonic nonlinear warp of SP and AP

Nothing in anonymize.py is modified. Results are written to
./phase3_experiment_results and never touch phase-2 results or the source audio.
"""

import json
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
INPUT = ROOT / "public" / "samples" / "speaker_anonymization" / "input.wav"
OUT_DIR = ROOT / "phase3_experiment_results"
CACHE = OUT_DIR / "cache"
AUDIO_DIR = OUT_DIR / "audio"
FIG_DIR = OUT_DIR / "figures"
METRIC_DIR = OUT_DIR / "metrics"
TABLE_DIR = OUT_DIR / "tables"
LOG_PATH = OUT_DIR / "run.log"

SR = 16000
FRAME_PERIOD = 5.0
ALPHA = 0.5
GENDER = "male"
PITCH_FLOOR = 30.0
PITCH_CEILING = 600.0
MAX_FORMANT = 5000.0
TIME_STEP = 0.01

SCHEMES = ["A", "B_keep", "B_one", "C"]


def ensure_dirs():
    for path in (OUT_DIR, CACHE, AUDIO_DIR, FIG_DIR, METRIC_DIR, TABLE_DIR):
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


def world_analysis(y, sr, cache_path):
    if cache_path.exists():
        log("cache hit: %s" % cache_path.name)
        d = np.load(cache_path)
        return d["f0"], d["t"], d["sp"], d["ap"]
    f0, t = pw.harvest(y, sr, f0_floor=PITCH_FLOOR, f0_ceil=PITCH_CEILING, frame_period=FRAME_PERIOD)
    sp = pw.cheaptrick(y, f0, t, sr)
    ap = pw.d4c(y, f0, t, sr)
    np.savez_compressed(cache_path, f0=f0, t=t, sp=sp, ap=ap)
    return f0, t, sp, ap


def finalize_waveform(y_out, target_len):
    y_out = np.asarray(y_out, dtype=np.float64)
    if len(y_out) > target_len:
        y_out = y_out[:target_len]
    elif len(y_out) < target_len:
        y_out = np.pad(y_out, (0, target_len - len(y_out)))
    return np.clip(y_out, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- transforms


def warp_linear_sp(sp, alpha):
    """Identical to anonymize._warp_spectral_envelope (floor-fill high tail)."""
    n = sp.shape[1]
    grid = np.linspace(0.0, 1.0, n, dtype=np.float64)
    pos = grid / alpha
    valid = pos <= 1.0
    out = np.empty_like(sp, dtype=np.float64)
    for t in range(sp.shape[0]):
        frame = sp[t]
        floor = float(frame.min())
        if valid.any():
            out[t, valid] = np.interp(pos[valid], grid, frame)
        out[t, ~valid] = floor
    return out


def warp_linear_ap(ap, alpha, tail):
    n = ap.shape[1]
    grid = np.linspace(0.0, 1.0, n, dtype=np.float64)
    pos = grid / alpha
    valid = pos <= 1.0
    out = ap.copy()
    for t in range(ap.shape[0]):
        frame = ap[t]
        if valid.any():
            out[t, valid] = np.interp(pos[valid], grid, frame)
        if tail == "one":
            out[t, ~valid] = 1.0
        # tail == "keep" leaves original AP values in the high tail
    return out


def estimate_anchors(y, sr, t_pw, cache_path):
    """Per-frame F1..F5 (Burg, 5 ms) resampled onto the WORLD frame grid."""
    if cache_path.exists():
        log("cache hit: %s" % cache_path.name)
        return np.load(cache_path)["anchors"]
    sound = parselmouth.Sound(y, sampling_frequency=sr)
    formant = sound.to_formant_burg(
        time_step=0.005, max_number_of_formants=5, maximum_formant=MAX_FORMANT
    )
    ft = np.asarray(formant.xs(), dtype=np.float64)
    F = np.empty((5, ft.shape[0]), dtype=np.float64)
    for k in range(5):
        vals = np.array([formant.get_value_at_time(k + 1, tt) for tt in ft], dtype=np.float64)
        vals[~np.isfinite(vals)] = np.nan
        vals[vals <= 0.0] = np.nan
        F[k] = vals

    anchors = np.full((t_pw.shape[0], 5), np.nan, dtype=np.float64)
    for k in range(5):
        vals = F[k]
        mask = np.isfinite(vals)
        if mask.sum() == 0:
            continue
        idx = np.arange(vals.shape[0], dtype=np.float64)
        filled = np.interp(idx, idx[mask], vals[mask])
        filled = sig.medfilt(filled, kernel_size=5)
        # resample to WORLD times (outside range -> nan handled by fallback identity)
        lo = ft[mask].min()
        hi = ft[mask].max()
        yv = np.interp(t_pw, ft[mask], filled[mask])
        yv[(t_pw < lo) | (t_pw > hi)] = np.nan
        anchors[:, k] = yv
    np.savez_compressed(cache_path, anchors=anchors)
    return anchors


def warp_formant(data, sr, anchors, f0_pw, alpha):
    """Monotonic piecewise-linear frequency warp through formant anchors.

    knots_old = [0, F1..F5, nyquist]  ->  knots_new = [0, a*F1..a*F5, nyquist].
    Unvoiced frames are left unchanged (identity), so fricatives survive.
    """
    nyquist = sr / 2.0
    n = data.shape[1]
    freq = np.linspace(0.0, nyquist, n, dtype=np.float64)
    out = data.copy()
    for t in range(data.shape[0]):
        if f0_pw[t] <= 0.0:
            continue
        row = anchors[t]
        valid = row[np.isfinite(row) & (row > 0.0) & (row < 0.9 * nyquist)]
        if valid.size > 1:
            keep = [valid[0]]
            for v in valid[1:]:
                if v > keep[-1]:
                    keep.append(v)
            valid = np.asarray(keep, dtype=np.float64)
        if valid.size < 1:
            continue
        old = np.concatenate(([0.0], valid, [nyquist]))
        new = np.concatenate(([0.0], alpha * valid, [nyquist]))
        f_old = np.interp(freq, new, old)
        out[t] = np.interp(f_old, freq, data[t])
    return out


def synthesize_scheme(scheme, y, sr, f0, t, sp, ap, anchors):
    f0_synth = f0 * ALPHA
    f0_synth[f0 <= 0.0] = 0.0
    if scheme == "A":
        sp_w = warp_linear_sp(sp, ALPHA)
        ap_w = ap
    elif scheme in ("B_keep", "B_one"):
        sp_w = warp_linear_sp(sp, ALPHA)
        ap_w = warp_linear_ap(ap, ALPHA, tail="keep" if scheme == "B_keep" else "one")
    elif scheme == "C":
        sp_w = warp_formant(sp, sr, anchors, f0, ALPHA)
        ap_w = warp_formant(ap, sr, anchors, f0, ALPHA)
    else:
        raise ValueError("unknown scheme %s" % scheme)

    y_out = pw.synthesize(f0_synth, sp_w, ap_w, sr, frame_period=FRAME_PERIOD)
    y_out = finalize_waveform(y_out, len(y))
    return y_out, sp_w, ap_w


# ---------------------------------------------------------------- measurement


def sp_to_db(sp):
    return 10.0 * np.log10(np.maximum(sp, 1e-12))


def bin_hz(n):
    return SR / (2.0 * (n - 1))


def detect_peaks(db_row, min_hz=60.0, max_hz=4500.0, distance_hz=80.0, prominence=2.0):
    n = len(db_row)
    if not np.all(np.isfinite(db_row)):
        return np.array([], dtype=np.float64)
    bhz = SR / (2.0 * (n - 1))
    distance = max(1, int(round(distance_hz / bhz)))
    peaks, _ = sig.find_peaks(db_row, distance=distance, prominence=prominence)
    freqs = peaks * bhz
    keep = (freqs >= min_hz) & (freqs <= max_hz)
    return freqs[keep]


def harvest_f0(path, cache_path=None):
    y, sr = load_mono(path)
    f0, t = pw.harvest(y, sr, f0_floor=PITCH_FLOOR, f0_ceil=PITCH_CEILING, frame_period=FRAME_PERIOD)
    return t, f0


def f0_track_stats(f0):
    v = np.asarray(f0, dtype=np.float64)
    v = v[np.isfinite(v) & (v > 0.0)]
    if v.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "median": float("nan"), "n": 0}
    return {"mean": float(v.mean()), "std": float(v.std()), "median": float(np.median(v)), "n": int(v.size)}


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


def formant_measure(path):
    y, sr = load_mono(path)
    sound = parselmouth.Sound(y, sampling_frequency=sr)
    pitch = sound.to_pitch_ac(
        time_step=TIME_STEP,
        pitch_floor=PITCH_FLOOR,
        pitch_ceiling=PITCH_CEILING,
        octave_jump_cost=0.35,
    )
    formant = sound.to_formant_burg(
        time_step=TIME_STEP, max_number_of_formants=5, maximum_formant=MAX_FORMANT
    )
    times = np.asarray(formant.xs(), dtype=np.float64)
    values = {}
    for k in (1, 2, 3, 4, 5):
        vals = np.array([formant.get_value_at_time(k, tt) for tt in times], dtype=np.float64)
        vals[~np.isfinite(vals)] = np.nan
        vals[vals <= 0.0] = np.nan
        values[k] = vals
    f0 = np.array([pitch.get_value_at_time(tt) for tt in times], dtype=np.float64)
    voiced = np.isfinite(f0) & (f0 > 0.0)
    rms = frame_rms(y, sr, times)
    return times, values, voiced, rms


def valid_mask(voiced, rms):
    if rms.size == 0:
        return np.zeros_like(voiced, dtype=bool)
    return voiced & (rms > float(np.percentile(rms, 25)))


def resample_valid(src_times, src_values, target_times):
    src_times = np.asarray(src_times, dtype=np.float64)
    src_values = np.asarray(src_values, dtype=np.float64)
    target_times = np.asarray(target_times, dtype=np.float64)
    out = np.interp(target_times, src_times, src_values)
    out[(target_times < src_times.min()) | (target_times > src_times.max())] = np.nan
    return out


def formant_stats(values, mask):
    vals = np.asarray(values, dtype=np.float64)[mask]
    vals = vals[np.isfinite(vals) & (vals > 0.0)]
    if vals.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "n": 0}
    return {"mean": float(vals.mean()), "median": float(np.median(vals)), "n": int(vals.size)}


def aligned_formant(in_times, in_vals, out_times, out_vals, valid_in):
    out_res = resample_valid(out_times, out_vals, in_times)
    mask = valid_in & np.isfinite(in_vals) & np.isfinite(out_res) & (in_vals > 0) & (out_res > 0)
    if mask.sum() == 0:
        return {"n": 0, "ratio_median": float("nan"), "ratio_mean": float("nan"), "mae_hz": float("nan")}
    ratio = out_res[mask] / in_vals[mask]
    return {
        "n": int(mask.sum()),
        "ratio_median": float(np.median(ratio)),
        "ratio_mean": float(ratio.mean()),
        "mae_hz": float(np.mean(np.abs(out_res[mask] - in_vals[mask]))),
    }


def matched_peak_ratio(input_sp, other_sp, f0_mask, alpha, min_other_hz=40.0):
    """Match each input SP peak to the nearest peak in the other envelope."""
    pairs = []
    missing = 0
    total = 0
    for t in range(input_sp.shape[0]):
        if not f0_mask[t]:
            continue
        ip = detect_peaks(sp_to_db(input_sp[t]))
        op = detect_peaks(sp_to_db(other_sp[t]), min_hz=min_other_hz)
        for pk in ip:
            total += 1
            target = alpha * pk
            tol = max(50.0, 0.10 * target)
            if op.size == 0:
                missing += 1
                continue
            dist = np.abs(op - target)
            j = int(np.argmin(dist))
            if dist[j] <= tol:
                pairs.append((float(pk), float(op[j])))
            else:
                missing += 1
    if not pairs:
        return {"n_pairs": 0, "ratio_median": float("nan"), "error_mad": float("nan"), "missing_frac": 1.0}
    arr = np.array(pairs, dtype=np.float64)
    ratio = arr[:, 1] / arr[:, 0]
    err = np.abs(ratio - alpha)
    return {
        "n_pairs": int(arr.shape[0]),
        "ratio_median": float(np.median(ratio)),
        "error_mad": float(np.median(err)),
        "missing_frac": float(missing / total) if total else 0.0,
    }


def spurious_fraction(input_sp, other_sp, f0_mask, alpha):
    spurious = 0
    total = 0
    for t in range(input_sp.shape[0]):
        if not f0_mask[t]:
            continue
        ip = detect_peaks(sp_to_db(input_sp[t]))
        op = detect_peaks(sp_to_db(other_sp[t]), min_hz=40.0)
        targets = alpha * ip
        for pk in op:
            total += 1
            if targets.size == 0:
                spurious += 1
                continue
            dist = np.abs(targets - pk)
            tol = np.maximum(50.0, 0.10 * targets)
            if not np.any(dist <= tol):
                spurious += 1
    return float(spurious / total) if total else 0.0


def max_jump_p99(input_sp, other_sp, f0_mask):
    jumps = []
    for t in range(input_sp.shape[0]):
        if not f0_mask[t]:
            continue
        db = sp_to_db(other_sp[t])
        if db.size > 1:
            jumps.append(float(np.max(np.abs(np.diff(db)))))
    return float(np.percentile(jumps, 99)) if jumps else float("nan")


def lsd_between(input_sp, output_sp, f0_in, f0_out, freq_limit=5000.0):
    n = input_sp.shape[1]
    bhz = SR / (2.0 * (n - 1))
    limit_idx = min(n, int(freq_limit / bhz) + 1)
    mask = (f0_in > 0.0) & (f0_out > 0.0)
    d_in = sp_to_db(input_sp)[mask, :limit_idx]
    d_out = sp_to_db(output_sp)[mask, :limit_idx]
    if d_in.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((d_out - d_in) ** 2)))


# ---------------------------------------------------------------- figures


def mean_voiced_db(sp, f0):
    m = f0 > 0.0
    return sp_to_db(sp)[m].mean(axis=0)


def per_scheme_figure(scheme, input_db, warped_db, output_db, in_formants, out_formants):
    n = input_db.shape[0]
    freq = np.linspace(0.0, SR / 2.0, n)
    plt.figure(figsize=(11, 5.5))
    plt.plot(freq, input_db, label="input SP", color="tab:blue", lw=1.6)
    plt.plot(freq, warped_db, label="warped SP (transform)", color="tab:orange", lw=1.3)
    plt.plot(freq, output_db, label="resynthesized output SP", color="tab:green", lw=1.3)
    for fv in in_formants:
        if np.isfinite(fv):
            plt.axvline(fv, color="tab:blue", ls="--", lw=0.9, alpha=0.7)
    for fv in out_formants:
        if np.isfinite(fv):
            plt.axvline(fv, color="tab:red", ls=":", lw=1.1, alpha=0.9)
    plt.xlim(0, 5000)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Voiced-frame mean spectral envelope (dB)")
    plt.title("Spectral envelope: %s" % scheme)
    plt.grid(alpha=0.25)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / ("%s_sp.png" % scheme), dpi=130)
    plt.close()


def summary_figure(rows):
    labels = ["F1", "F2", "F3", "F4", "F5"]
    schemes = [r["scheme"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    x = np.arange(len(labels))
    width = 0.2
    for i, r in enumerate(rows):
        vals = [r["formants"][str(k)]["ratio_median"] for k in (1, 2, 3, 4, 5)]
        ax.bar(x + (i - 1.5) * width, vals, width, label=r["scheme"])
    ax.axhline(0.5, color="tab:red", ls="--", lw=1.2, label="target 0.5")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Aligned output/input ratio (median)")
    ax.set_title("Formant scaling ratio per scheme")
    ax.grid(alpha=0.25, axis="y")
    ax.legend(loc="upper right")

    ax = axes[1]
    names = [r["scheme"] for r in rows]
    lsd = [r["lsd"]["below5k"] for r in rows]
    err = [r["sp_peak"]["output_error_mad"] for r in rows]
    xx = np.arange(len(names))
    ax.bar(xx - 0.2, lsd, 0.4, label="LSD (dB, 0-5k)")
    ax.bar(xx + 0.2, err, 0.4, label="SP peak error MAD")
    ax.set_xticks(xx)
    ax.set_xticklabels(names)
    ax.set_title("LSD and SP peak mapping error")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25, axis="y")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "summary.png", dpi=130)
    plt.close()


# ---------------------------------------------------------------- main


def main():
    ensure_dirs()
    if LOG_PATH.exists():
        LOG_PATH.unlink()
    log("phase3 A/B/C experiment start")
    log("input: %s  alpha=%.1f  WORLD harvest %.0f-%.0f Hz" % (INPUT, ALPHA, PITCH_FLOOR, PITCH_CEILING))

    y, sr = load_mono(INPUT)
    f0, t, sp, ap = world_analysis(y, sr, CACHE / "input_world.npz")
    anchors = estimate_anchors(y, sr, t, CACHE / "input_anchors.npz")
    log("WORLD frames=%d  voiced=%d  anchors shape=%s" % (f0.shape[0], int((f0 > 0).sum()), anchors.shape))

    # input references
    ref_f0 = f0_track_stats(f0)
    in_times, in_vals, in_voiced, in_rms = formant_measure(INPUT)
    in_valid = valid_mask(in_voiced, in_rms)
    ref_formants = {str(k): formant_stats(in_vals[k], in_valid) for k in (1, 2, 3, 4, 5)}
    log("input F0: %s" % json.dumps(ref_f0, ensure_ascii=False))
    log("input F1-F5 medians: %s" % json.dumps({str(k): round(ref_formants[str(k)]["median"], 1) for k in (1, 2, 3, 4, 5)}, ensure_ascii=False))

    rows = []
    for scheme in SCHEMES:
        wav_path = AUDIO_DIR / ("%s.wav" % scheme)
        warp_path = CACHE / ("%s_warped.npz" % scheme)
        metric_path = METRIC_DIR / ("%s.json" % scheme)

        if metric_path.exists() and wav_path.exists() and warp_path.exists():
            log("[%s] cache hit for metrics; skip" % scheme)
            metrics = json.loads(metric_path.read_text(encoding="utf-8"))
            rows.append(metrics)
            continue

        t0 = time.perf_counter()
        if wav_path.exists():
            log("[%s] cache hit for wav" % scheme)
            y_out = load_mono(wav_path)[0]
            wd = np.load(warp_path)
            sp_w, ap_w = wd["sp_w"], wd["ap_w"]
        else:
            y_out, sp_w, ap_w = synthesize_scheme(scheme, y, sr, f0, t, sp, ap, anchors)
            sf.write(str(wav_path), y_out, sr)
            np.savez_compressed(warp_path, sp_w=sp_w, ap_w=ap_w)
            log("[%s] synthesized in %.2f s" % (scheme, time.perf_counter() - t0))
        elapsed_synth = time.perf_counter() - t0

        t1 = time.perf_counter()
        out_world = CACHE / ("%s_out_world.npz" % scheme)
        if out_world.exists():
            od = np.load(out_world)
            f0_out, sp_out = od["f0"], od["sp"]
        else:
            y_out64 = y_out.astype(np.float64)
            f0_out, t_out = pw.harvest(y_out64, sr, f0_floor=PITCH_FLOOR, f0_ceil=PITCH_CEILING, frame_period=FRAME_PERIOD)
            sp_out = pw.cheaptrick(y_out64, f0_out, t_out, sr)
            np.savez_compressed(out_world, f0=f0_out, sp=sp_out, t=t_out)

        out_f0_stats = f0_track_stats(f0_out)
        both = (f0 > 0.0) & (f0_out > 0.0)
        f0_ratio = f0_out[both] / f0[both]
        f0_aligned = {
            "ratio_median": float(np.median(f0_ratio)) if f0_ratio.size else float("nan"),
            "mae_hz": float(np.mean(np.abs(f0_out[both] - f0[both] * ALPHA))) if both.sum() else float("nan"),
        }

        out_times, out_vals, out_voiced, out_rms = formant_measure(wav_path)
        out_valid = valid_mask(out_voiced, out_rms)
        formants = {}
        for k in (1, 2, 3, 4, 5):
            s_in = ref_formants[str(k)]
            s_out = formant_stats(out_vals[k], out_valid)
            al = aligned_formant(in_times, in_vals[k], out_times, out_vals[k], in_valid)
            formants[str(k)] = {
                "in_median": s_in["median"],
                "out_median": s_out["median"],
                "in_n": s_in["n"],
                "out_n": s_out["n"],
                "ratio_median": al["ratio_median"],
                "ratio_mean": al["ratio_mean"],
                "mae_hz": al["mae_hz"],
                "aligned_n": al["n"],
            }

        f0_mask = f0 > 0.0
        trans_peak = matched_peak_ratio(sp, sp_w, f0_mask, ALPHA)
        out_peak = matched_peak_ratio(sp, sp_out, f0_mask, ALPHA)
        sp_peak = {
            "transform_ratio_median": trans_peak["ratio_median"],
            "transform_error_mad": trans_peak["error_mad"],
            "output_ratio_median": out_peak["ratio_median"],
            "output_error_mad": out_peak["error_mad"],
            "output_missing_frac": out_peak["missing_frac"],
            "spurious_frac": spurious_fraction(sp, sp_out, f0_mask, ALPHA),
            "max_jump_p99_db": max_jump_p99(sp, sp_w, f0_mask),
        }

        lsd = {
            "full": lsd_between(sp, sp_out, f0, f0_out, freq_limit=SR / 2.0),
            "below5k": lsd_between(sp, sp_out, f0, f0_out, freq_limit=5000.0),
        }

        metrics = {
            "scheme": scheme,
            "elapsed_synth_s": round(elapsed_synth, 3),
            "f0": {
                "in": ref_f0,
                "out": out_f0_stats,
                "aligned_ratio_median": f0_aligned["ratio_median"],
                "aligned_mae_hz": f0_aligned["mae_hz"],
            },
            "formants": formants,
            "sp_peak": sp_peak,
            "lsd": lsd,
        }
        metric_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        rows.append(metrics)
        elapsed_meas = time.perf_counter() - t1
        metrics["elapsed_meas_s"] = round(elapsed_meas, 3)
        metric_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

        # per-scheme figure
        in_med = [ref_formants[str(k)]["median"] for k in (1, 2, 3, 4, 5)]
        out_med = [formants[str(k)]["out_median"] for k in (1, 2, 3, 4, 5)]
        per_scheme_figure(
            scheme,
            mean_voiced_db(sp, f0),
            mean_voiced_db(sp_w, f0),
            mean_voiced_db(sp_out, f0_out),
            in_med,
            out_med,
        )
        log("[%s] metrics done: F0 ratio=%.3f  F1-F5 ratios=%s  LSD5k=%.2f dB  synth=%.2fs meas=%.2fs" % (
            scheme, f0_aligned["ratio_median"],
            ",".join("%.2f" % formants[str(k)]["ratio_median"] for k in (1, 2, 3, 4, 5)),
            lsd["below5k"], elapsed_synth, elapsed_meas,
        ))

    summary_figure(rows)
    _write_summary(rows, ref_f0)
    log("phase3 experiment done")


def _write_summary(rows, ref_f0):
    with open(TABLE_DIR / "summary.csv", "w", encoding="utf-8") as fh:
        fh.write("scheme,f0_in_median,f0_out_median,f0_ratio,f0_mae_hz,F1_ratio,F2_ratio,F3_ratio,F4_ratio,F5_ratio,sp_out_ratio,sp_out_err_mad,spurious_frac,max_jump_p99_db,lsd_below5k,elapsed_synth_s,elapsed_meas_s\n")
        for r in rows:
            f = r["formants"]
            spk = r["sp_peak"]
            fh.write(
                "%s,%.1f,%.1f,%.3f,%.1f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%.2f\n"
                % (
                    r["scheme"],
                    ref_f0["median"], r["f0"]["out"]["median"], r["f0"]["aligned_ratio_median"], r["f0"]["aligned_mae_hz"],
                    f["1"]["ratio_median"], f["2"]["ratio_median"], f["3"]["ratio_median"], f["4"]["ratio_median"], f["5"]["ratio_median"],
                    spk["output_ratio_median"], spk["output_error_mad"], spk["spurious_frac"], spk["max_jump_p99_db"],
                    r["lsd"]["below5k"], r["elapsed_synth_s"], r["elapsed_meas_s"],
                )
            )

    with open(TABLE_DIR / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# A/B/C 对比汇总（alpha=0.5）\n\n")
        fh.write("| 方案 | F0中位 输入→输出 | F0比值 | F1 | F2 | F3 | F4 | F5 | SP峰输出比值 | SP峰误差MAD | 伪峰占比 | LSD(0-5k,dB) | 合成(s) | 测量(s) |\n")
        fh.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
        for r in rows:
            f = r["formants"]
            spk = r["sp_peak"]
            fh.write(
                "| %s | %.1f→%.1f | %.3f | %.2f | %.2f | %.2f | %.2f | %.2f | %.3f | %.3f | %.3f | %.2f | %.2f | %.2f |\n"
                % (
                    r["scheme"],
                    ref_f0["median"], r["f0"]["out"]["median"], r["f0"]["aligned_ratio_median"],
                    f["1"]["ratio_median"], f["2"]["ratio_median"], f["3"]["ratio_median"], f["4"]["ratio_median"], f["5"]["ratio_median"],
                    spk["output_ratio_median"], spk["output_error_mad"], spk["spurious_frac"],
                    r["lsd"]["below5k"], r["elapsed_synth_s"], r["elapsed_meas_s"],
                )
            )


if __name__ == "__main__":
    main()
