# -*- coding: utf-8 -*-
"""Phase-4 feedback formant compensation on top of the A (SP-only) baseline.

Reads phase-3 A metrics to derive robust, global compensation from the
Burg F1..F5 ratios, then sweeps the global SP frequency scale and a soft
high-frequency rolloff. A per-formant monotone map is also evaluated.

Measurement口径 is identical to phase 3 (imported from phase3_experiment).
Nothing in anonymize.py is modified.
"""

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import pyworld as pw

import phase3_experiment as P3


ROOT = P3.ROOT
INPUT = P3.INPUT
ALPHA = P3.ALPHA
SR = P3.SR
OUT = ROOT / "phase4_results"
CACHE = OUT / "cache"
AUDIO = OUT / "audio"
METRIC = OUT / "metrics"
FIG = OUT / "figures"
TABLE = OUT / "tables"
LOG = OUT / "run.log"


def ensure_dirs():
    for p in (OUT, CACHE, AUDIO, METRIC, FIG, TABLE):
        p.mkdir(parents=True, exist_ok=True)


def log(msg):
    line = time.strftime("[%Y-%m-%d %H:%M:%S] ") + str(msg)
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_a_metrics():
    path = P3.METRIC_DIR / "A.json"
    return json.loads(path.read_text(encoding="utf-8"))


def pava_nondec(y):
    x = np.asarray(y, dtype=np.float64)
    blocks = [[float(x[0])]]
    for v in x[1:]:
        blocks.append([float(v)])
        while len(blocks) >= 2 and np.mean(blocks[-2]) > np.mean(blocks[-1]):
            merged = blocks[-2] + blocks[-1]
            blocks = blocks[:-2] + [merged]
    out = []
    for b in blocks:
        out.extend([np.mean(b)] * len(b))
    return np.asarray(out, dtype=np.float64)


def enforce_min_slope(old, new, min_slope=0.05):
    old = np.asarray(old, dtype=np.float64)
    new = np.asarray(new, dtype=np.float64).copy()
    for k in range(1, len(new)):
        new[k] = max(new[k], new[k - 1] + min_slope * (old[k] - old[k - 1]))
    return new


def compute_feedback(a):
    """Return robust global scale and per-formant monotone knots."""
    r = np.array([a["formants"][str(k)]["ratio_median"] for k in (1, 2, 3, 4, 5)], dtype=np.float64)
    fmed = np.array([a["formants"][str(k)]["in_median"] for k in (1, 2, 3, 4, 5)], dtype=np.float64)
    r_hat = float(np.median(r))
    s_hat = float(ALPHA ** 2 / r_hat)

    c = np.clip(ALPHA / r, 0.4, 1.2)
    target = ALPHA * fmed * c
    old = np.concatenate(([0.0], fmed))
    new = np.concatenate(([0.0], pava_nondec(target)))
    new = enforce_min_slope(old, new, min_slope=0.05)
    # extend to Nyquist with the last segment slope
    nyq = SR / 2.0
    slope = (new[-1] - new[-2]) / (old[-1] - old[-2])
    old_full = np.concatenate((old, [nyq]))
    new_full = np.concatenate((new, [new[-1] + slope * (nyq - old[-1])]))
    return r, fmed, s_hat, old_full, new_full


def warp_linear_tail(sp, s, tail, sigma):
    n = sp.shape[1]
    grid = np.linspace(0.0, 1.0, n, dtype=np.float64)
    pos = grid / s
    valid = pos <= 1.0
    nyq = SR / 2.0
    out = np.empty_like(sp, dtype=np.float64)
    invalids = np.flatnonzero(~valid)
    last_valid = int(np.flatnonzero(valid).max()) if valid.any() else 0
    for t in range(sp.shape[0]):
        frame = sp[t]
        floor = float(frame.min())
        if valid.any():
            out[t, valid] = np.interp(pos[valid], grid, frame)
        if tail == "hard":
            out[t, ~valid] = floor
        else:
            bval = out[t, last_valid] if last_valid > 0 else floor
            for j in invalids:
                dhz = (grid[j] - s) * nyq
                att = np.exp(-0.5 * (dhz / sigma) ** 2)
                out[t, j] = max(bval * att, floor)
    return out


def warp_piecewise_tail(sp, old, new, tail, sigma):
    nyq = SR / 2.0
    n = sp.shape[1]
    freq = np.linspace(0.0, nyq, n, dtype=np.float64)
    max_new = float(new[-1])
    valid = freq <= max_new
    out = np.empty_like(sp, dtype=np.float64)
    f_old = np.interp(freq, new, old)
    last_valid = int(np.flatnonzero(valid).max()) if valid.any() else 0
    for t in range(sp.shape[0]):
        frame = sp[t]
        floor = float(frame.min())
        if valid.any():
            out[t, valid] = np.interp(f_old[valid], freq, frame)
        if tail == "hard":
            out[t, ~valid] = floor
        else:
            bval = out[t, last_valid] if last_valid > 0 else floor
            for j in np.flatnonzero(~valid):
                dhz = freq[j] - max_new
                att = np.exp(-0.5 * (dhz / sigma) ** 2)
                out[t, j] = max(bval * att, floor)
    return out


def synth(y, sr, f0, ap, sp_w):
    f0s = f0 * ALPHA
    f0s[f0 <= 0.0] = 0.0
    out = pw.synthesize(f0s, sp_w, ap, sr, frame_period=P3.FRAME_PERIOD)
    return P3.finalize_waveform(out, len(y))


def measure(name, params, sp_w, y, sr, f0, sp, ap, in_formants):
    wav_path = AUDIO / ("%s.wav" % name)
    if wav_path.exists():
        y_out = P3.load_mono(wav_path)[0]
    else:
        t0 = time.perf_counter()
        y_out = synth(y, sr, f0, ap, sp_w)
        sf.write(str(wav_path), y_out, sr)
        params["elapsed_synth_s"] = round(time.perf_counter() - t0, 3)

    t1 = time.perf_counter()
    out_world = CACHE / ("%s_out_world.npz" % name)
    if out_world.exists():
        od = np.load(out_world)
        f0_out, sp_out = od["f0"], od["sp"]
    else:
        y64 = y_out.astype(np.float64)
        f0_out, t_out = pw.harvest(y64, sr, f0_floor=P3.PITCH_FLOOR, f0_ceil=P3.PITCH_CEILING, frame_period=P3.FRAME_PERIOD)
        sp_out = pw.cheaptrick(y64, f0_out, t_out, sr)
        np.savez_compressed(out_world, f0=f0_out, sp=sp_out, t=t_out)

    f0_in_stats = P3.f0_track_stats(f0)
    f0_out_stats = P3.f0_track_stats(f0_out)
    both = (f0 > 0.0) & (f0_out > 0.0)
    f0_ratio = f0_out[both] / f0[both]

    out_times, out_vals, out_voiced, out_rms = P3.formant_measure(wav_path)
    out_valid = P3.valid_mask(out_voiced, out_rms)
    formants = {}
    for k in (1, 2, 3, 4, 5):
        s_in = in_formants["stats"][str(k)]
        s_out = P3.formant_stats(out_vals[k], out_valid)
        al = P3.aligned_formant(in_formants["times"], in_formants["values"][k], out_times, out_vals[k], in_formants["valid"])
        formants[str(k)] = {
            "in_median": s_in["median"],
            "out_median": s_out["median"],
            "ratio_median": al["ratio_median"],
            "ratio_mean": al["ratio_mean"],
            "mae_hz": al["mae_hz"],
            "aligned_n": al["n"],
        }

    f0_mask = f0 > 0.0
    out_peak = P3.matched_peak_ratio(sp, sp_out, f0_mask, ALPHA)
    lsd = {
        "full": P3.lsd_between(sp, sp_out, f0, f0_out, freq_limit=SR / 2.0),
        "below5k": P3.lsd_between(sp, sp_out, f0, f0_out, freq_limit=5000.0),
    }
    ratios = np.array([formants[str(k)]["ratio_median"] for k in (1, 2, 3, 4, 5)], dtype=np.float64)
    formant_mae = float(np.mean(np.abs(ratios - ALPHA)))
    metrics = {
        "scheme": name,
        "params": params,
        "f0": {
            "in": f0_in_stats,
            "out": f0_out_stats,
            "aligned_ratio_median": float(np.median(f0_ratio)) if f0_ratio.size else float("nan"),
            "aligned_mae_hz": float(np.mean(np.abs(f0_out[both] - f0[both] * ALPHA))) if both.sum() else float("nan"),
        },
        "formants": formants,
        "formant_ratios": {str(k): formants[str(k)]["ratio_median"] for k in (1, 2, 3, 4, 5)},
        "formant_mae_vs_target": formant_mae,
        "sp_peak": {
            "transform_ratio_median": P3.matched_peak_ratio(sp, sp_w, f0_mask, ALPHA)["ratio_median"],
            "output_ratio_median": out_peak["ratio_median"],
            "output_error_mad": out_peak["error_mad"],
            "spurious_frac": P3.spurious_fraction(sp, sp_out, f0_mask, ALPHA),
            "max_jump_p99_db": P3.max_jump_p99(sp, sp_w, f0_mask),
        },
        "lsd": lsd,
        "elapsed_meas_s": round(time.perf_counter() - t1, 3),
    }
    (METRIC / ("%s.json" % name)).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def main():
    ensure_dirs()
    if LOG.exists():
        LOG.unlink()
    log("phase4 feedback compensation start")

    a = load_a_metrics()
    r, fmed, s_hat, old_knots, new_knots = compute_feedback(a)
    log("A ratios F1-F5: %s" % np.round(r, 3))
    log("robust global scale s_hat = alpha^2 / median(r) = %.4f" % s_hat)
    log("per-formant knots old=%s new=%s" % (np.round(old_knots, 0), np.round(new_knots, 0)))

    y, sr = P3.load_mono(INPUT)
    f0, t, sp, ap = P3.world_analysis(y, sr, CACHE / "input_world.npz")

    # input formant references (same as phase 3)
    in_times, in_vals, in_voiced, in_rms = P3.formant_measure(INPUT)
    in_valid = P3.valid_mask(in_voiced, in_rms)
    in_ref = {
        "times": in_times,
        "values": in_vals,
        "valid": in_valid,
        "stats": {str(k): P3.formant_stats(in_vals[k], in_valid) for k in (1, 2, 3, 4, 5)},
    }

    hard_sweep = [0.28, 0.32, 0.36, 0.40, 0.44]
    soft_sweep = [(0.32, 500), (0.32, 1000), (0.40, 500), (0.40, 1000), (0.50, 500), (0.50, 1000)]

    variants = []
    for s in hard_sweep:
        variants.append(("g%03d_hard" % int(round(s * 100)), "linear", s, "hard", None))
    for s, sigma in soft_sweep:
        variants.append(("g%03d_soft%d" % (int(round(s * 100)), sigma), "linear", s, "soft", sigma))
    variants.append(("pf_hard", "piecewise", None, "hard", None))

    rows = []
    for name, kind, s, tail, sigma in variants:
        metric_path = METRIC / ("%s.json" % name)
        if metric_path.exists() and (AUDIO / ("%s.wav" % name)).exists():
            log("[%s] cache hit" % name)
            rows.append(json.loads(metric_path.read_text(encoding="utf-8")))
            continue
        params = {"kind": kind, "tail": tail}
        if kind == "linear":
            params["s"] = s
            if tail == "soft":
                params["sigma_hz"] = sigma
            sp_w = warp_linear_tail(sp, s, tail, sigma)
        else:
            params["old_knots"] = np.round(old_knots, 1).tolist()
            params["new_knots"] = np.round(new_knots, 1).tolist()
            sp_w = warp_piecewise_tail(sp, old_knots, new_knots, tail, sigma)
        m = measure(name, params, sp_w, y, sr, f0, sp, ap, in_ref)
        rows.append(m)
        log("[%s] F1-F5=%s mae=%.3f lsd5k=%.2f jump=%.2f" % (
            name,
            np.round(np.array([m["formants"][str(k)]["ratio_median"] for k in (1, 2, 3, 4, 5)]), 2).tolist(),
            m["formant_mae_vs_target"], m["lsd"]["below5k"], m["sp_peak"]["max_jump_p99_db"],
        ))

    # baseline A reference row (from phase 3)
    a_row = {
        "scheme": "A",
        "params": {"kind": "linear", "s": 0.5, "tail": "hard"},
        "formant_ratios": {str(k): a["formants"][str(k)]["ratio_median"] for k in (1, 2, 3, 4, 5)},
        "formant_mae_vs_target": float(np.mean(np.abs(np.array([a["formants"][str(k)]["ratio_median"] for k in (1, 2, 3, 4, 5)]) - ALPHA))),
        "lsd": a["lsd"],
        "sp_peak": a["sp_peak"],
        "f0": a["f0"],
    }
    all_rows = [a_row] + rows
    _write_tables(all_rows)
    _plots(all_rows, s_hat)
    log("phase4 done")


def _write_tables(rows):
    with open(TABLE / "summary.csv", "w", encoding="utf-8") as fh:
        fh.write("scheme,F1,F2,F3,F4,F5,formant_mae,lsd_below5k,max_jump_p99,sp_out_ratio,sp_out_err_mad,spurious_frac\n")
        for r in rows:
            fr = r["formant_ratios"]
            fh.write(
                "%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%.3f,%.3f,%.3f\n"
                % (
                    r["scheme"],
                    fr["1"], fr["2"], fr["3"], fr["4"], fr["5"],
                    r["formant_mae_vs_target"], r["lsd"]["below5k"], r["sp_peak"]["max_jump_p99_db"],
                    r["sp_peak"]["output_ratio_median"], r["sp_peak"]["output_error_mad"], r["sp_peak"]["spurious_frac"],
                )
            )

    with open(TABLE / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Phase4 反馈补偿结果（目标 0.5）\n\n")
        fh.write("| 方案 | F1 | F2 | F3 | F4 | F5 | 共振峰MAE | LSD(0-5k) | 最大跳变P99 | SP峰输出比值 |\n")
        fh.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
        for r in rows:
            fr = r["formant_ratios"]
            fh.write("| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.3f | %.2f | %.2f | %.3f |\n" % (
                r["scheme"], fr["1"], fr["2"], fr["3"], fr["4"], fr["5"],
                r["formant_mae_vs_target"], r["lsd"]["below5k"], r["sp_peak"]["max_jump_p99_db"],
                r["sp_peak"]["output_ratio_median"],
            ))


def _plots(rows, s_hat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hard = [r for r in rows if r["params"].get("tail") == "hard" and r["params"].get("kind") == "linear"]
    hard = sorted(hard, key=lambda r: r["params"]["s"])
    ss = [r["params"]["s"] for r in hard]
    mae = [r["formant_mae_vs_target"] for r in hard]
    lsd = [r["lsd"]["below5k"] for r in hard]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(ss, mae, "o-", color="tab:blue", label="formant MAE vs 0.5")
    ax1.set_xlabel("Global SP scale s (A baseline = 0.5)")
    ax1.set_ylabel("Formant MAE vs target 0.5", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.axvline(s_hat, color="tab:red", ls="--", lw=1.1, label="robust s_hat=%.3f" % s_hat)
    ax2 = ax1.twinx()
    ax2.plot(ss, lsd, "s--", color="tab:green", label="LSD 0-5k (dB)")
    ax2.set_ylabel("LSD 0-5k (dB)", color="tab:green")
    ax2.tick_params(axis="y", labelcolor="tab:green")
    ax1.grid(alpha=0.25)
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left")
    plt.title("Global feedback compensation sweep (hard tail)")
    plt.tight_layout()
    plt.savefig(FIG / "sweep_hard.png", dpi=130)
    plt.close()

    # grouped F1-F5 ratio bar for key variants
    key_names = ["A", "g032_hard", "g036_hard", "g040_hard", "g040_soft1000", "pf_hard"]
    key = [r for r in rows if r["scheme"] in key_names]
    labels = ["F1", "F2", "F3", "F4", "F5"]
    x = np.arange(len(labels))
    width = 0.13
    plt.figure(figsize=(11, 5))
    for i, r in enumerate(key):
        vals = [r["formant_ratios"][str(k)] for k in (1, 2, 3, 4, 5)]
        plt.bar(x + (i - len(key) / 2 + 0.5) * width, vals, width, label=r["scheme"])
    plt.axhline(0.5, color="tab:red", ls="--", lw=1.2, label="target 0.5")
    plt.xticks(x, labels)
    plt.ylabel("Aligned output/input ratio")
    plt.title("F1-F5 ratios: baseline vs feedback variants")
    plt.grid(alpha=0.25, axis="y")
    plt.legend(loc="upper right", ncol=2)
    plt.tight_layout()
    plt.savefig(FIG / "formants.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    main()
