#!/usr/bin/env python3
"""Analyze the small threshold-transfer pilot.

Reads calibration_pilot/records.jsonl + thresholds.json and writes descriptive
tables, hypothesis checks, and figures.  Thresholds come only from the
calibration split; the test split is used for evaluation only.  This is a
pilot: no TPR@1%FPR claim is made and no threshold is tuned on test data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ks_2samp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_RUN = REPO / "evidence/bench/calibration_pilot"
DEFAULT_OUT = REPO / "evidence/bench/calibration_pilot_analysis"
LABELS = {
    "A": "A (official AudioSeal)",
    "A_T": "A_T (adapted; payload broken)",
    "P": "P (PerTh confidence)",
    "Parallel_A_P": "Parallel A+P",
    "PA_TFM": "PA-TFM (independent)",
    "Parallel_AT_P": "Parallel A_T+P (diag.)",
    "MaskNet_AT_P": "MaskNet A_T+P (historical)",
}
METHODS = {
    "A": ("A",),
    "A_T": ("A_T",),
    "P": ("P",),
    "Parallel_A_P": ("A", "P"),
    "PA_TFM": ("A", "P"),
    "Parallel_AT_P": ("A_T", "P"),
    "MaskNet_AT_P": ("A_T", "P"),
}
CHANNELS = ["A", "A_T", "P"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def display_path(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_records(path: Path) -> list[dict]:
    out = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def mean_sd(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return {"n": 0, "mean": None, "sd": None, "p50": None,
                "p90": None, "min": None, "max": None}
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 6),
        "sd": round(float(a.std(ddof=1)), 6) if a.size > 1 else 0.0,
        "p50": round(float(np.percentile(a, 50)), 6),
        "p90": round(float(np.percentile(a, 90)), 6),
        "min": round(float(a.min()), 6),
        "max": round(float(a.max()), 6),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0])
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metric_row(method: str, condition: str, m: dict, kind: str) -> dict:
    if "fpr" not in m:
        return {
            "kind": kind, "method": method, "condition": condition,
            "feasible": m.get("feasible", False),
            "thresholds": None, "n_neg": None, "fp": None, "fpr": None,
            "fpr_wilson_lo": None, "fpr_wilson_hi": None,
            "fpr_cluster_lo": None, "fpr_cluster_hi": None,
            "n_pos": None, "tp": None, "tpr": None,
            "tpr_wilson_lo": None, "tpr_wilson_hi": None,
            "tpr_cluster_lo": None, "tpr_cluster_hi": None,
            "payload_tpr": None,
            "cal_tpr": None, "cal_fpr": None, "cal_fp": None,
            "cal_n_neg": None, "cal_n_pos": None,
        }
    fw = m.get("fpr_wilson95") or [None, None]
    fc = m.get("fpr_cluster_bootstrap95") or [None, None]
    tw = m.get("tpr_wilson95") or [None, None]
    tc = m.get("tpr_cluster_bootstrap95") or [None, None]
    return {
        "kind": kind,
        "method": method,
        "condition": condition,
        "feasible": True,
        "thresholds": json.dumps(m.get("thresholds")),
        "n_neg": m.get("n_neg"),
        "fp": m.get("fp"),
        "fpr": m.get("fpr"),
        "fpr_wilson_lo": fw[0],
        "fpr_wilson_hi": fw[1],
        "fpr_cluster_lo": fc[0],
        "fpr_cluster_hi": fc[1],
        "n_pos": m.get("n_pos"),
        "tp": m.get("tp"),
        "tpr": m.get("tpr"),
        "tpr_wilson_lo": tw[0],
        "tpr_wilson_hi": tw[1],
        "tpr_cluster_lo": tc[0],
        "tpr_cluster_hi": tc[1],
        "payload_tpr": m.get("payload_tpr"),
        "cal_tpr": None, "cal_fpr": None, "cal_fp": None,
        "cal_n_neg": None, "cal_n_pos": None,
    }


def score_stats(records: list[dict], split: str, role: str,
                method: str | None, condition: str, channel: str) -> dict:
    values = []
    for r in records:
        if r["split"] != split or r["role"] != role or r["condition"] != condition:
            continue
        if role == "positive" and r.get("method") != method:
            continue
        v = r.get("scores", {}).get(channel)
        if v is not None and math.isfinite(float(v)):
            values.append(float(v))
    return mean_sd(values)


def ks_against_na(records: list[dict], split: str, role: str,
                  method: str | None, condition: str, channel: str) -> dict:
    def collect(cond):
        vals = []
        for r in records:
            if r["split"] != split or r["role"] != role or r["condition"] != cond:
                continue
            if role == "positive" and r.get("method") != method:
                continue
            v = r.get("scores", {}).get(channel)
            if v is not None and math.isfinite(float(v)):
                vals.append(float(v))
        return vals

    base = collect("NA")
    cur = collect(condition)
    if not base or not cur:
        return {"ks": None, "ks_pvalue": None,
                "mean_shift": None, "p90_shift": None}
    res = ks_2samp(cur, base)
    base_stat = mean_sd(base)
    cur_stat = mean_sd(cur)
    return {
        "ks": round(float(res.statistic), 6),
        "ks_pvalue": round(float(res.pvalue), 8),
        "mean_shift": round(float(cur_stat["mean"] - base_stat["mean"]), 6),
        "p90_shift": round(float(cur_stat["p90"] - base_stat["p90"]), 6),
    }


def heatmap(ax, mat, rows, cols, title, vmin, vmax, fmt=".2f", cmap="viridis",
            clip_note=None):
    arr = np.asarray(mat, dtype=float)
    im = ax.imshow(arr, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, fontsize=8)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([LABELS.get(r, r) for r in rows], fontsize=8)
    ax.set_title(title, fontsize=10)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if not np.isfinite(arr[i, j]):
                ax.text(j, i, "n/a", ha="center", va="center",
                        fontsize=7, color="grey")
                continue
            color = "white" if arr[i, j] < (vmin + vmax) / 2 else "black"
            ax.text(j, i, format(arr[i, j], fmt), ha="center", va="center",
                    color=color, fontsize=7)
    if clip_note:
        ax.set_xlabel(clip_note, fontsize=7)
    return im


def build_summary(records: list[dict], thresholds: dict) -> dict:
    config = thresholds["config"]
    methods = config["methods"]
    conditions = config["conditions"]
    fixed = thresholds["test"]["fixed_clean"]
    oracle = thresholds["test"]["oracle"]

    metric_rows = []
    for method in methods:
        cal = thresholds["thresholds"]["empirical"].get(method, {})
        for cond in conditions:
            row = metric_row(
                method, cond, fixed.get(cond, {}).get(method, {}), "fixed_clean")
            if cond == "NA" and cal.get("feasible"):
                row.update({
                    "cal_tpr": cal.get("cal_tpr"),
                    "cal_fpr": cal.get("cal_fpr"),
                    "cal_fp": cal.get("cal_fp"),
                    "cal_n_neg": cal.get("cal_n_neg"),
                    "cal_n_pos": cal.get("cal_n_pos"),
                })
            metric_rows.append(row)
            metric_rows.append(metric_row(
                method, cond, oracle.get(cond, {}).get(method, {}), "oracle"))

    score_rows = []
    ks_rows = []
    for channel in CHANNELS:
        for cond in conditions:
            stat = score_stats(records, "test", "negative", None, cond, channel)
            ks = ks_against_na(records, "test", "negative", None, cond, channel)
            score_rows.append({"role": "negative", "method": None,
                               "channel": channel, "condition": cond,
                               **stat, **ks})
            if cond != "NA":
                ks_rows.append({"role": "negative", "method": None,
                                "channel": channel, "condition": cond, **ks})
    for method in methods:
        channels = METHODS.get(method, ())
        for channel in channels:
            for cond in conditions:
                stat = score_stats(records, "test", "positive", method, cond, channel)
                ks = ks_against_na(records, "test", "positive", method, cond, channel)
                score_rows.append({"role": "positive", "method": method,
                                   "channel": channel, "condition": cond,
                                   **stat, **ks})
                if cond != "NA":
                    ks_rows.append({"role": "positive", "method": method,
                                    "channel": channel, "condition": cond, **ks})

    # H1: fixed clean FPR drift, speaker-cluster lower bound > 1%.
    h1 = []
    for row in metric_rows:
        if row["kind"] != "fixed_clean" or row["condition"] == "NA":
            continue
        if not row.get("feasible"):
            continue
        lower = row.get("fpr_cluster_lo")
        h1.append({
            "method": row["method"], "condition": row["condition"],
            "fpr": row["fpr"], "cluster_lo": lower,
            "wilson_lo": row.get("fpr_wilson_lo"),
            "trigger": bool(lower is not None and lower > 0.01),
        })

    # H2: fixed-threshold TPR drop > 10pp and oracle gain > 10pp.
    fixed_by = {(r["method"], r["condition"]): r for r in metric_rows
                if r["kind"] == "fixed_clean" and r.get("feasible")}
    oracle_by = {(r["method"], r["condition"]): r for r in metric_rows
                 if r["kind"] == "oracle" and r.get("feasible")}
    h2 = []
    for method in methods:
        base = fixed_by.get((method, "NA"))
        if not base:
            continue
        for cond in conditions:
            if cond == "NA":
                continue
            cur = fixed_by.get((method, cond))
            orc = oracle_by.get((method, cond))
            if not cur or not orc:
                continue
            drop = base["tpr"] - cur["tpr"]
            gain = orc["tpr"] - cur["tpr"]
            h2.append({
                "method": method, "condition": cond,
                "tpr_NA": base["tpr"], "tpr_fixed": cur["tpr"],
                "tpr_oracle": orc["tpr"],
                "tpr_drop_vs_NA": round(drop, 6),
                "oracle_gain": round(gain, 6),
                "trigger": bool(drop > 0.10 and gain > 0.10),
            })

    # H3: negative score distribution shift (KS > 0.2 with upward shift).
    h3 = []
    for row in ks_rows:
        if row["role"] != "negative":
            continue
        ks = row.get("ks")
        shift = row.get("mean_shift")
        p90_shift = row.get("p90_shift")
        h3.append({
            "channel": row["channel"], "condition": row["condition"],
            "ks": ks, "mean_shift": shift, "p90_shift": p90_shift,
            "trigger": bool(ks is not None and ks > 0.2 and
                            ((shift is not None and shift > 0) or
                             (p90_shift is not None and p90_shift > 0))),
        })

    # H4: channel drift divergence for the dual-channel Parallel system.
    h4 = {"method": "Parallel_A_P", "conditions": []}
    neg_ks = {(r["channel"], r["condition"]): r for r in ks_rows
              if r["role"] == "negative"}
    for cond in conditions:
        if cond == "NA":
            continue
        a = neg_ks.get(("A", cond), {})
        p = neg_ks.get(("P", cond), {})
        if a.get("ks") is None or p.get("ks") is None:
            continue
        ks_gap = abs(a["ks"] - p["ks"])
        mean_gap = abs((a.get("mean_shift") or 0.0) - (p.get("mean_shift") or 0.0))
        h4["conditions"].append({
            "condition": cond,
            "ks_A": a["ks"], "ks_P": p["ks"], "ks_gap": round(ks_gap, 6),
            "mean_shift_A": a.get("mean_shift"),
            "mean_shift_P": p.get("mean_shift"),
            "mean_shift_gap": round(mean_gap, 6),
            "trigger": bool(ks_gap > 0.2 or mean_gap > 0.2),
        })
    h4["trigger"] = any(c["trigger"] for c in h4["conditions"])

    return {
        "schema": "a045.calibration_pilot.analysis.v1",
        "generated_at": utc_now(),
        "run_dir": display_path(DEFAULT_RUN),
        "config": config,
        "metric_rows": metric_rows,
        "score_rows": score_rows,
        "hypotheses": {
            "H1_fpr_drift": {"trigger": any(r["trigger"] for r in h1),
                              "rows": h1},
            "H2_tpr_loss": {"trigger": any(r["trigger"] for r in h2),
                             "rows": h2},
            "H3_score_shift": {"trigger": any(r["trigger"] for r in h3),
                                "rows": h3},
            "H4_channel_heterogeneity": h4,
        },
        "caveats": [
            "Pilot only: calibration and test sets are deliberately small.",
            "Thresholds are fitted on calibration speakers only; test is evaluation-only.",
            f"No TPR@1%FPR claim: {config['test_neg_limit']} test negatives "
            "cannot resolve a 1% FPR.",
            "P is PerTh decoder confidence, not an independent detector.",
            "A_T payload is known broken (0/180); its payload TPR is not a usable metric.",
            "MP3/Opus use libsndfile defaults, not the paper's attack settings.",
            "H3/H4 use descriptive KS statistics and are not multiplicity-corrected.",
        ],
    }


def figure_fpr(summary: dict, out: Path, methods: list[str],
               conditions: list[str]) -> Path:
    fixed = {(r["method"], r["condition"]): r for r in summary["metric_rows"]
             if r["kind"] == "fixed_clean"}
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    mat = []
    n_neg = None
    for m in methods:
        row = []
        for c in conditions:
            r = fixed.get((m, c), {})
            fpr = r.get("fpr") if r.get("feasible") else None
            row.append(np.nan if fpr is None else fpr)
            if fpr is not None and n_neg is None:
                n_neg = r.get("n_neg")
        mat.append(row)
    arr = np.asarray(mat, dtype=float)
    finite = arr[np.isfinite(arr)]
    vmax = max(0.2, float(finite.max()) if finite.size else 0.2)
    title = ("Test FPR under fixed clean thresholds (pilot"
             + (f", n_neg={n_neg}" if n_neg is not None else "") + ")")
    im = heatmap(ax, arr, methods, conditions, title,
                 0.0, min(1.0, vmax), fmt=".2f", cmap="magma",
                 clip_note="exploratory only; see tables for false-positive counts")
    fig.colorbar(im, ax=ax, label="FPR", fraction=0.046, pad=0.02)
    fig.suptitle("Threshold-transfer pilot: fixed clean thresholds applied to test conditions",
                 fontsize=11)
    fig.tight_layout()
    path = out / "fpr_fixed.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def figure_tpr(summary: dict, out: Path, methods: list[str],
               conditions: list[str]) -> Path:
    fixed = {(r["method"], r["condition"]): r for r in summary["metric_rows"]
             if r["kind"] == "fixed_clean"}
    oracle = {(r["method"], r["condition"]): r for r in summary["metric_rows"]
              if r["kind"] == "oracle"}
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.2))
    mats = []
    for kind, by in [("fixed clean", fixed), ("condition oracle", oracle)]:
        mats.append(np.asarray([
            [by.get((m, c), {}).get("tpr", np.nan)
             if by.get((m, c), {}).get("feasible") else np.nan
             for c in conditions] for m in methods], dtype=float))
    mats.append(mats[1] - mats[0])
    ims = []
    ims.append(heatmap(axes[0], mats[0], methods, conditions,
                       "TPR: fixed clean threshold", 0.0, 1.0, fmt=".2f"))
    ims.append(heatmap(axes[1], mats[1], methods, conditions,
                       "TPR: per-condition oracle threshold (upper bound, not deployable)",
                       0.0, 1.0, fmt=".2f"))
    ims.append(heatmap(axes[2], mats[2], methods, conditions,
                       "TPR headroom: oracle − fixed (positive = fixed threshold loses TPR)",
                       -1.0, 1.0, fmt=".2f", cmap="coolwarm"))
    for ax, im in zip(axes, ims):
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle("Pilot: fixed clean thresholds vs condition oracle; oracle uses calibration data only",
                 fontsize=11)
    fig.tight_layout()
    path = out / "tpr_fixed_vs_oracle.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figure_negative_ecdf(summary: dict, records: list[dict], out: Path,
                         conditions: list[str]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    n_neg = summary["config"]["test_neg_limit"]
    for ax, channel in zip(axes, CHANNELS):
        for cond in conditions:
            vals = sorted(
                float(r["scores"][channel]) for r in records
                if r["split"] == "test" and r["role"] == "negative"
                and r["condition"] == cond)
            if not vals:
                continue
            y = np.arange(1, len(vals) + 1) / len(vals)
            style = {"NA": dict(color="black", linewidth=2.4),
                     "MP3": dict(color="tab:blue"),
                     "OPUS": dict(color="tab:orange"),
                     "GN20": dict(color="tab:red"),
                     "RS8": dict(color="tab:green"),
                     "LP3400": dict(color="tab:purple")}.get(cond, {})
            ax.step(vals, y, where="post", label=cond, **style)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("negative raw score")
        ax.set_ylabel("ECDF")
        ax.set_title(f"channel {channel}: test negatives (n={n_neg})")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle("Pilot: negative score distributions under clean and attacked transport; no threshold applied",
                 fontsize=11)
    fig.tight_layout()
    path = out / "negative_score_ecdf.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_analysis(summary: dict, out: Path) -> None:
    lines = ["# Threshold-transfer pilot analysis", "",
             f"- generated: {summary['generated_at']}",
             f"- methods: {', '.join(summary['config']['methods'])}",
             f"- conditions: {', '.join(summary['config']['conditions'])}",
             f"- alpha: {summary['config']['alpha']}",
             f"- calibration clips: {summary['config']['cal_limit']}",
             f"- test positives: {summary['config']['test_pos_limit']}",
             f"- test negatives: {summary['config']['test_neg_limit']}",
             ""]
    fixed = [r for r in summary["metric_rows"]
             if r["kind"] == "fixed_clean" and r["condition"] == "NA"]
    lines += ["## Fixed clean thresholds", "",
              "| method | channels | thresholds | cal TPR | cal FPR |",
              "|---|---|---|---:|---:|"]
    for r in fixed:
        if not r.get("feasible"):
            lines.append(f"| {r['method']} | n/a | infeasible | n/a | n/a |")
            continue
        tau = json.loads(r["thresholds"])
        lines.append(
            f"| {r['method']} | {', '.join(METHODS[r['method']])} | "
            f"{' / '.join(f'{t:.6f}' for t in tau)} | "
            f"{r['cal_tpr']:.3f} | "
            f"{r['cal_fpr']:.3f} ({r['cal_fp']}/{r['cal_n_neg']}) |")
    lines.append("")

    lines += ["## Test FPR/TPR under fixed clean thresholds", ""]
    for cond in summary["config"]["conditions"]:
        lines.append(f"### {cond}")
        lines.append("")
        lines.append("| method | FPR (fp/n) | FPR Wilson 95% | FPR cluster 95% | "
                     "TPR (tp/n) | TPR Wilson 95% | TPR cluster 95% | payload TPR |")
        lines.append("|---|---|---|---|---|---|---|---:|")
        for r in summary["metric_rows"]:
            if r["kind"] != "fixed_clean" or r["condition"] != cond:
                continue
            if not r.get("feasible"):
                lines.append(f"| {r['method']} | infeasible | n/a | n/a | n/a | n/a | n/a | n/a |")
                continue
            payload = ("n/a" if r["payload_tpr"] is None
                       else f"{r['payload_tpr']:.3f}")
            lines.append(
                f"| {r['method']} | {r['fpr']:.3f} ({r['fp']}/{r['n_neg']}) | "
                f"[{r['fpr_wilson_lo']:.3f}, {r['fpr_wilson_hi']:.3f}] | "
                f"[{r['fpr_cluster_lo']:.3f}, {r['fpr_cluster_hi']:.3f}] | "
                f"{r['tpr']:.3f} ({r['tp']}/{r['n_pos']}) | "
                f"[{r['tpr_wilson_lo']:.3f}, {r['tpr_wilson_hi']:.3f}] | "
                f"[{r['tpr_cluster_lo']:.3f}, {r['tpr_cluster_hi']:.3f}] | "
                f"{payload} |")
        lines.append("")

    lines += ["## Hypothesis checks", ""]
    for key, title in [("H1_fpr_drift", "H1: fixed-threshold FPR drift"),
                       ("H2_tpr_loss", "H2: TPR loss vs oracle"),
                       ("H3_score_shift", "H3: negative score shift"),
                       ("H4_channel_heterogeneity", "H4: A/P channel heterogeneity")]:
        block = summary["hypotheses"][key]
        lines.append(f"### {title}: **{'TRIGGERED' if block['trigger'] else 'NOT TRIGGERED'}**")
        lines.append("")
        if key == "H1_fpr_drift":
            lines.append("| method | condition | FPR | cluster 95% low | Wilson 95% low | trigger |")
            lines.append("|---|---|---:|---:|---:|---|")
            for r in block["rows"]:
                lines.append(
                    f"| {r['method']} | {r['condition']} | {r['fpr']:.3f} | "
                    f"{r['cluster_lo']:.3f} | {r['wilson_lo']:.3f} | "
                    f"{'yes' if r['trigger'] else 'no'} |")
        elif key == "H2_tpr_loss":
            lines.append("| method | condition | TPR NA | TPR fixed | TPR oracle | "
                         "drop vs NA | oracle gain | trigger |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---|")
            for r in block["rows"]:
                lines.append(
                    f"| {r['method']} | {r['condition']} | {r['tpr_NA']:.3f} | "
                    f"{r['tpr_fixed']:.3f} | {r['tpr_oracle']:.3f} | "
                    f"{r['tpr_drop_vs_NA']:.3f} | {r['oracle_gain']:.3f} | "
                    f"{'yes' if r['trigger'] else 'no'} |")
        elif key == "H3_score_shift":
            lines.append("| channel | condition | KS | mean shift | p90 shift | trigger |")
            lines.append("|---|---|---:|---:|---:|---|")
            for r in block["rows"]:
                lines.append(
                    f"| {r['channel']} | {r['condition']} | {r['ks']:.3f} | "
                    f"{r['mean_shift']:.3f} | {r['p90_shift']:.3f} | "
                    f"{'yes' if r['trigger'] else 'no'} |")
        else:
            lines.append("| condition | KS A | KS P | KS gap | mean shift A | mean shift P | trigger |")
            lines.append("|---|---:|---:|---:|---:|---:|---|")
            for r in block["conditions"]:
                lines.append(
                    f"| {r['condition']} | {r['ks_A']:.3f} | {r['ks_P']:.3f} | "
                    f"{r['ks_gap']:.3f} | {r['mean_shift_A']:.3f} | "
                    f"{r['mean_shift_P']:.3f} | "
                    f"{'yes' if r['trigger'] else 'no'} |")
        lines.append("")

    lines += ["## Caveats", ""] + [f"- {c}" for c in summary["caveats"]]
    (out / "analysis.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=str(DEFAULT_RUN))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    run_dir = Path(args.run).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)

    thresholds = json.loads((run_dir / "thresholds.json").read_text())
    records = load_records(run_dir / "records.jsonl")
    summary = build_summary(records, thresholds)
    summary["run_dir"] = display_path(run_dir)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (out / "tables").mkdir(parents=True, exist_ok=True)
    write_csv(out / "tables" / "test_metrics.csv", summary["metric_rows"])
    write_csv(out / "tables" / "score_distributions.csv", summary["score_rows"])
    write_analysis(summary, out)

    methods = thresholds["config"]["methods"]
    conditions = thresholds["config"]["conditions"]
    figures = [
        figure_fpr(summary, out / "figures", methods, conditions),
        figure_tpr(summary, out / "figures", methods, conditions),
        figure_negative_ecdf(summary, records, out / "figures", conditions),
    ]
    manifest = {
        "schema": "a045.calibration_pilot.figures.v1",
        "source_run": display_path(run_dir),
        "generated_at": utc_now(),
        "figures": [
            {"path": display_path(p), "sha256": sha256_file(p)}
            for p in figures
        ],
        "caveats": summary["caveats"],
    }
    (out / "figures.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    checksum_path = out / "checksums.sha256"
    entries = []
    for p in sorted(out.rglob("*")):
        if not p.is_file() or p.resolve() == checksum_path.resolve():
            continue
        entries.append(f"{sha256_file(p)}  {p.relative_to(out)}")
    checksum_path.write_text("\n".join(entries) + "\n")
    print(f"[out] {out}", flush=True)


if __name__ == "__main__":
    main()