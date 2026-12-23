#!/usr/bin/env python3
"""Analyze the formal 30-clip run.

Descriptive statistics only: no threshold is calibrated, no TPR/FPR is
claimed.  Confidence intervals use a speaker-cluster bootstrap (10 speakers,
3 clips each), because clips from one speaker are not independent.

Outputs (default `evidence/bench/formal30_analysis/`):
  summary.json
  tables/*.csv
  figures/*.png
  figures.json
  checksums.sha256
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUN = REPO / "evidence/bench/formal30"
OUT = REPO / "evidence/bench/formal30_analysis"

VARIANTS = ["clean", "A", "A_T", "P", "Parallel_A_P",
            "Parallel_AT_P", "PA_TFM", "MaskNet_AT_P"]
CONDITIONS = ["NA", "MP3", "OPUS", "GN20", "RS8", "LP3400"]
PRIMARY = {
    "clean": ("A", "P"),
    "A": ("A",),
    "A_T": ("A_T",),
    "P": ("P",),
    "Parallel_A_P": ("A", "P"),
    "Parallel_AT_P": ("A_T", "P"),
    "PA_TFM": ("A", "P"),
    "MaskNet_AT_P": ("A_T", "P"),
}
PAYLOAD_CHANNEL = {
    "A": "A_bit_acc",
    "A_T": "A_T_bit_acc",
    "Parallel_A_P": "A_bit_acc",
    "Parallel_AT_P": "A_T_bit_acc",
    "PA_TFM": "A_bit_acc",
    "MaskNet_AT_P": "A_T_bit_acc",
}
LABELS = {
    "clean": "clean (no watermark)",
    "A": "A (official AudioSeal)",
    "A_T": "A_T (adapted; payload broken)",
    "P": "P (PerTh confidence)",
    "Parallel_A_P": "Parallel A+P",
    "Parallel_AT_P": "Parallel A_T+P (diag.)",
    "PA_TFM": "PA-TFM (independent, default)",
    "MaskNet_AT_P": "MaskNet A_T+P (historical)",
}
COLORS = plt.get_cmap("tab10")
BOOT = 2000
BOOT_SEED = 20261121
PAIRS = [
    ("A", "P", "A − P"),
    ("Parallel_A_P", "A", "Parallel − A"),
    ("Parallel_A_P", "P", "Parallel − P"),
    ("A", "A_T", "A − A_T"),
    ("PA_TFM", "Parallel_A_P", "PA-TFM − Parallel"),
    ("MaskNet_AT_P", "Parallel_AT_P", "MaskNet − Parallel(A_T+P)"),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def display_path(path: Path | str) -> str:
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


def load_run(run_dir: Path) -> tuple[dict, dict, list[dict]]:
    config = json.loads((run_dir / "config.json").read_text())
    run = json.loads((run_dir / "run.json").read_text())
    records = []
    for sid in config["ids"]:
        path = run_dir / "samples" / sid.replace(":", "_") / "record.json"
        if not path.exists():
            continue
        rec = json.loads(path.read_text())
        if rec.get("status") == "ok" and rec.get("config_signature") == config["config_signature"]:
            records.append(rec)
    return config, run, records


def vals(records: list[dict], variant: str, cond: str, fn) -> list[float]:
    out = []
    for rec in records:
        try:
            v = fn(rec["variants"][variant], cond)
        except Exception:
            v = None
        if v is None:
            continue
        try:
            v = float(v)
        except Exception:
            continue
        if math.isfinite(v):
            out.append(v)
    return out


def quality(rec_item: dict, cond: str, key: str):
    q = rec_item["quality_end_to_end"][cond]
    if not q:
        return None
    if cond == "NA" and key == "snr_db" and rec_item["identity"].startswith("no watermark"):
        return None
    return q.get(key)


def quality_attacked(rec_item: dict, cond: str, key: str):
    q = rec_item["quality_vs_attacked_clean"].get(cond)
    return None if not q else q.get(key)


def score(rec_item: dict, cond: str, channel: str):
    return rec_item["scores"][cond].get(channel)


def primary(rec_item: dict, cond: str, variant: str):
    channels = PRIMARY[variant]
    return max(rec_item["scores"][cond][c] for c in channels)


def payload_exact(rec_item: dict, cond: str, variant: str):
    key = PAYLOAD_CHANNEL.get(variant)
    if key is None:
        return None
    return 1.0 if float(rec_item["scores"][cond][key]) >= 1.0 - 1e-9 else 0.0


def mean_sd(v: list[float]) -> dict:
    a = np.asarray(v, dtype=float)
    if a.size == 0:
        return {"n": 0, "mean": None, "sd": None, "median": None, "min": None, "max": None}
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 6),
        "sd": round(float(a.std(ddof=1)), 6) if a.size > 1 else 0.0,
        "median": round(float(np.median(a)), 6),
        "min": round(float(a.min()), 6),
        "max": round(float(a.max()), 6),
    }


def cluster_bootstrap(vals_by_clip: list[float], speakers: list[str],
                      n_boot: int = BOOT, seed: int = BOOT_SEED) -> dict:
    a = np.asarray(vals_by_clip, dtype=float)
    sp = np.asarray(speakers)
    if a.size == 0:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "n_clips": 0, "n_speakers": 0}
    groups = {}
    for s in sorted(set(sp)):
        groups[s] = a[sp == s]
    keys = list(groups)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        pick = rng.choice(keys, size=len(keys), replace=True)
        sample = np.concatenate([groups[k] for k in pick])
        means.append(float(sample.mean()))
    return {
        "mean": round(float(a.mean()), 6),
        "ci95_low": round(float(np.percentile(means, 2.5)), 6),
        "ci95_high": round(float(np.percentile(means, 97.5)), 6),
        "n_clips": int(a.size),
        "n_speakers": len(keys),
    }


def group_by_speaker(records: list[dict], variant: str, cond: str, fn,
                     keep_clip_ids: bool = False):
    vals_by_clip, speakers, clip_ids = [], [], []
    for rec in records:
        try:
            v = fn(rec["variants"][variant], cond)
        except Exception:
            v = None
        if v is None:
            continue
        v = float(v)
        if not math.isfinite(v):
            continue
        vals_by_clip.append(v)
        speakers.append(rec["sample"]["speaker_id"])
        clip_ids.append(rec["sample"]["id"])
    return vals_by_clip, speakers, clip_ids


def paired_by_speaker(records: list[dict], variant_a: str, variant_b: str,
                      cond: str, fn_a, fn_b):
    diffs, speakers = [], []
    for rec in records:
        try:
            va = fn_a(rec["variants"][variant_a], cond)
            vb = fn_b(rec["variants"][variant_b], cond)
        except Exception:
            continue
        if va is None or vb is None:
            continue
        va, vb = float(va), float(vb)
        if not (math.isfinite(va) and math.isfinite(vb)):
            continue
        diffs.append(va - vb)
        speakers.append(rec["sample"]["speaker_id"])
    return diffs, speakers


def summarize(records: list[dict], config: dict) -> dict:
    variants = [v for v in config["variants"]]
    conditions = [c for c in config["conditions"]]
    quality_metrics = ["snr_db", "pesq_wb", "stoi"]
    detection_channels = ["A", "A_T", "P"]

    quality_tbl = {}
    for v in variants:
        quality_tbl[v] = {}
        for c in conditions:
            quality_tbl[v][c] = {
                m: mean_sd(vals(records, v, c, lambda item, cc, m=m: quality(item, cc, m)))
                for m in quality_metrics
            }
            quality_tbl[v][c]["vs_attacked_clean"] = {
                m: mean_sd(vals(records, v, c,
                                lambda item, cc, m=m: quality_attacked(item, cc, m)))
                for m in ["snr_db", "pesq_wb", "stoi"]
            }

    detection_tbl = {}
    for v in variants:
        detection_tbl[v] = {}
        for c in conditions:
            detection_tbl[v][c] = {
                ch: mean_sd(vals(records, v, c,
                                 lambda item, cc, ch=ch: score(item, cc, ch)))
                for ch in detection_channels
            }
            detection_tbl[v][c]["primary"] = mean_sd(
                vals(records, v, c, lambda item, cc, v=v: primary(item, cc, v)))
            detection_tbl[v][c]["payload_exact"] = mean_sd(
                vals(records, v, c, lambda item, cc, v=v: payload_exact(item, cc, v)))

    # Speaker-cluster descriptive CIs for clean-condition means.
    cluster_clean = {}
    for v in variants:
        cluster_clean[v] = {}
        for name, fn in [
            ("snr_db", lambda item, cc: quality(item, cc, "snr_db")),
            ("pesq_wb", lambda item, cc: quality(item, cc, "pesq_wb")),
            ("stoi", lambda item, cc: quality(item, cc, "stoi")),
            ("primary", lambda item, cc: primary(item, cc, v)),
        ]:
            values, speakers, _ = group_by_speaker(records, v, "NA", fn)
            cluster_clean[v][name] = cluster_bootstrap(values, speakers)

    # Paired effects at NA.
    paired_effects = {}
    for a, b, label in PAIRS:
        paired_effects[label] = {}
        for metric, fa, fb in [
            ("snr_db", lambda item, c: quality(item, c, "snr_db"),
             lambda item, c: quality(item, c, "snr_db")),
            ("pesq_wb", lambda item, c: quality(item, c, "pesq_wb"),
             lambda item, c: quality(item, c, "pesq_wb")),
            ("stoi", lambda item, c: quality(item, c, "stoi"),
             lambda item, c: quality(item, c, "stoi")),
        ]:
            diffs, speakers = paired_by_speaker(records, a, b, "NA", fa, fb)
            paired_effects[label][metric] = cluster_bootstrap(diffs, speakers)
        diffs, speakers = paired_by_speaker(
            records, a, b, "NA",
            lambda item, c, a=a: primary(item, c, a),
            lambda item, c, b=b: primary(item, c, b))
        paired_effects[label]["primary"] = cluster_bootstrap(diffs, speakers)

    # Attack deltas relative to NA, per method and metric.
    robustness = {}
    for v in variants:
        robustness[v] = {}
        for c in conditions:
            if c == "NA":
                continue
            robustness[v][c] = {}
            for metric, fn in [
                ("snr_db", lambda item, cc: quality(item, cc, "snr_db")),
                ("pesq_wb", lambda item, cc: quality(item, cc, "pesq_wb")),
                ("stoi", lambda item, cc: quality(item, cc, "stoi")),
                ("primary", lambda item, cc: primary(item, cc, v)),
            ]:
                diffs, speakers = paired_by_speaker(
                    records, v, v, c, fn,
                    lambda item, cc, fn=fn: fn(item, "NA"))
                robustness[v][c][metric] = cluster_bootstrap(diffs, speakers)

    # Descriptive pass counts, NOT TPR/FPR.
    success = {}
    for v in variants:
        success[v] = {}
        for c in conditions:
            n = len(records)
            presence = sum(
                1 for rec in records
                if primary(rec["variants"][v], c, v) >= 0.5)
            payload_vals = [
                payload_exact(rec["variants"][v], c, v) for rec in records
            ]
            payload_count = None if all(x is None for x in payload_vals) else int(
                sum(x for x in payload_vals if x is not None))
            success[v][c] = {
                "n_clips": n,
                "presence_ge_0.5": presence,
                "payload_exact": payload_count,
                "payload_channel": PAYLOAD_CHANNEL.get(v),
            }

    # A_T / A payload detail.
    payload_detail = {}
    for v in variants:
        key = PAYLOAD_CHANNEL.get(v)
        if key is None:
            continue
        payload_detail[v] = {}
        for c in conditions:
            accs = vals(records, v, c, lambda item, cc, key=key: item["scores"][cc][key])
            a = np.asarray(accs, dtype=float)
            payload_detail[v][c] = {
                **mean_sd(accs),
                "exact_count": int((a >= 1.0 - 1e-9).sum()) if a.size else 0,
                "random_chance_bit_acc": 0.5,
                "random_chance_exact_16bit": round(2 ** -16, 10),
            }

    # PA-TFM default mask diagnostics (computed once per clip on clean audio).
    patfm_diag = {}
    for key in ["a_mean", "p_mean", "sum_mean", "a_max", "p_max"]:
        patfm_diag[key] = mean_sd(vals(
            records, "PA_TFM", "NA",
            lambda item, cc, key=key: item["diagnostics"][key]))

    # MaskNet mask stats and near-identity check against Parallel A_T+P audio.
    masknet = {"channel_A": {}, "channel_P": {}, "router_minus_parallel_db": {}}
    for ch in ("A", "P"):
        for stat in ("mean", "p10", "p90", "max"):
            vals_ch = []
            for rec in records:
                d = rec["variants"]["MaskNet_AT_P"]["diagnostics"]["channel_" + ch]
                vals_ch.append(d[stat])
            masknet[f"channel_{ch}"][stat] = mean_sd(vals_ch)
    for cond in conditions:
        diffs_db = []
        for rec in records:
            base = RUN / "samples" / rec["sample"]["id"].replace(":", "_")
            m_path = base / "audio" / "MaskNet_AT_P" / f"{cond}.wav"
            p_path = base / "audio" / "Parallel_AT_P" / f"{cond}.wav"
            c_path = base / "audio" / "clean" / f"{cond}.wav"
            if not (m_path.exists() and p_path.exists() and c_path.exists()):
                continue
            m, _ = sf.read(m_path, dtype="float32", always_2d=False)
            p, _ = sf.read(p_path, dtype="float32", always_2d=False)
            cl, _ = sf.read(c_path, dtype="float32", always_2d=False)
            n = min(len(m), len(p), len(cl))
            diff = m[:n] - p[:n]
            ref = p[:n] - cl[:n]
            num = float(np.mean(diff ** 2))
            den = float(np.mean(ref ** 2))
            if num > 0 and den > 0:
                diffs_db.append(10.0 * math.log10(num / den))
        masknet["router_minus_parallel_db"][cond] = mean_sd(diffs_db)

    attacks = {}
    for c in conditions:
        metas = [rec["variants"]["A"]["attack_meta"][c] for rec in records]
        attacks[c] = {
            "n": len(metas),
            "bytes_mean": mean_sd([m.get("bytes") for m in metas if m.get("bytes") is not None]),
            "bitrate_mean_kbps": mean_sd([m.get("approx_bitrate_kbps") for m in metas
                                          if m.get("approx_bitrate_kbps") is not None]),
        }

    return {
        "schema": "a045.formal30.analysis.v1",
        "generated_at": utc_now(),
        "run_dir": display_path(RUN),
        "config_signature": config["config_signature"],
        "scope": {
            "n_clips": len(records),
            "n_requested": len(config["ids"]),
            "n_speakers": len(set(rec["sample"]["speaker_id"] for rec in records)),
            "variants": variants,
            "conditions": conditions,
            "complete": len(records) == len(config["ids"]),
        },
        "caveats": [
            "Descriptive only: no threshold is calibrated and no TPR/FPR is claimed.",
            "Confidence intervals use a speaker-cluster bootstrap over 10 speakers.",
            "Presence>=0.5 counts are uncalibrated descriptive counts, not FPR/TPR.",
            "A_T payload is known near-random; A_T payload counts are diagnostic only.",
            "PA-TFM default is an independent implementation with self-chosen constants and is detection-failed by construction.",
            "MaskNet_AT_P is the historical router, not paper MaskNet.",
            "MP3/Opus use libsndfile defaults; attack settings are not from the paper.",
        ],
        "quality": quality_tbl,
        "detection": detection_tbl,
        "cluster_clean": cluster_clean,
        "paired_effects_NA": paired_effects,
        "attack_deltas": robustness,
        "success_counts": success,
        "payload_detail": payload_detail,
        "patfm_mask_diagnostics": patfm_diag,
        "masknet": masknet,
        "attacks": attacks,
    }


def write_tables(summary: dict, out: Path) -> None:
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    # Quality long table.
    rows = []
    for v, by_cond in summary["quality"].items():
        for c, rec in by_cond.items():
            for metric in ("snr_db", "pesq_wb", "stoi"):
                stat = rec[metric]
                rows.append({"variant": v, "condition": c, "metric": metric,
                             "where": "end_to_end", **stat})
            for metric in ("snr_db", "pesq_wb", "stoi"):
                stat = rec["vs_attacked_clean"][metric]
                rows.append({"variant": v, "condition": c, "metric": metric,
                             "where": "vs_attacked_clean", **stat})
    write_csv(tables / "quality.csv", rows)

    rows = []
    for v, by_cond in summary["detection"].items():
        for c, rec in by_cond.items():
            for metric in ("A", "A_T", "P", "primary", "payload_exact"):
                rows.append({"variant": v, "condition": c, "metric": metric, **rec[metric]})
    write_csv(tables / "detection.csv", rows)

    rows = []
    for v, by_cond in summary["attack_deltas"].items():
        for c, rec in by_cond.items():
            for metric, stat in rec.items():
                rows.append({"variant": v, "condition": c, "metric": metric,
                             "delta_vs_NA": stat["mean"],
                             "ci95_low": stat["ci95_low"],
                             "ci95_high": stat["ci95_high"],
                             "n_clips": stat["n_clips"],
                             "n_speakers": stat["n_speakers"]})
    write_csv(tables / "attack_deltas.csv", rows)

    rows = []
    for label, metrics in summary["paired_effects_NA"].items():
        for metric, stat in metrics.items():
            rows.append({"comparison": label, "metric": metric,
                         "mean_difference": stat["mean"],
                         "ci95_low": stat["ci95_low"],
                         "ci95_high": stat["ci95_high"],
                         "n_clips": stat["n_clips"],
                         "n_speakers": stat["n_speakers"]})
    write_csv(tables / "paired_effects_NA.csv", rows)

    rows = []
    for v, by_cond in summary["success_counts"].items():
        for c, rec in by_cond.items():
            rows.append({"variant": v, "condition": c, **rec})
    write_csv(tables / "success_counts.csv", rows)

    rows = []
    for v, by_cond in summary["payload_detail"].items():
        for c, rec in by_cond.items():
            rows.append({"variant": v, "condition": c, **rec})
    write_csv(tables / "payload_detail.csv", rows)

    rows = []
    for c, rec in summary["masknet"]["router_minus_parallel_db"].items():
        rows.append({"condition": c, "metric": "router_minus_parallel_db", **rec})
    write_csv(tables / "masknet_router.csv", rows)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0])
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean_nan(values):
    a = np.asarray([v for v in values if v is not None and math.isfinite(float(v))], dtype=float)
    return float(a.mean()) if a.size else float("nan")


def fig_quality_clean(summary: dict, out: Path) -> Path:
    variants = [v for v in summary["scope"]["variants"] if v != "clean"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, (metric, title) in zip(axes, [
            ("snr_db", "SNR vs original (dB)"),
            ("pesq_wb", "PESQ-WB vs original"),
            ("stoi", "STOI vs original")]):
        means = [summary["quality"][v]["NA"][metric]["mean"] for v in variants]
        sds = [summary["quality"][v]["NA"][metric]["sd"] for v in variants]
        x = np.arange(len(variants))
        ax.bar(x, means, yerr=sds, color=[COLORS(i % 10) for i in range(len(variants))],
               alpha=0.78, edgecolor="black", linewidth=0.4, capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[v] for v in variants], rotation=35, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylim(0, 40)
    axes[1].set_ylim(1, 5)
    axes[2].set_ylim(0.95, 1.001)
    fig.suptitle("Formal 30 clips, no attack: end-to-end quality (mean ± SD across clips)", fontsize=12)
    fig.tight_layout()
    path = out / "quality_clean.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def heatmap(ax, mat, rows, cols, title, vmin, vmax, fmt=".2f", cmap="viridis",
            mask_nan=True):
    arr = np.asarray(mat, dtype=float)
    if mask_nan:
        arr = np.where(np.isfinite(arr), arr, np.nan)
    im = ax.imshow(arr, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, fontsize=8)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([LABELS[r] for r in rows], fontsize=8)
    ax.set_title(title, fontsize=10)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if not np.isfinite(arr[i, j]):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=7, color="grey")
                continue
            color = "white" if arr[i, j] < (vmin + vmax) / 2 else "black"
            ax.text(j, i, format(arr[i, j], fmt), ha="center", va="center",
                    color=color, fontsize=7)
    return im


def fig_quality_heatmaps(summary: dict, out: Path) -> Path:
    variants = summary["scope"]["variants"]
    conditions = summary["scope"]["conditions"]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.4))
    specs = [("snr_db", "SNR vs original (dB)", 0, 40, "magma"),
             ("pesq_wb", "PESQ-WB vs original", 1.0, 4.65, "magma"),
             ("stoi", "STOI vs original", 0.90, 1.001, "magma")]
    for ax, (metric, title, lo, hi, cmap) in zip(axes, specs):
        mat = [[summary["quality"][v][c][metric]["mean"] for c in conditions]
               for v in variants]
        # clean/NA SNR is an identity path, not a quality result.
        if metric == "snr_db" and "clean" in variants:
            mat[variants.index("clean")][conditions.index("NA")] = np.nan
        im = heatmap(ax, mat, variants, conditions, title, lo, hi, fmt=".2f", cmap=cmap)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle("Formal 30 clips: end-to-end quality by method × condition (mean)", fontsize=12)
    fig.tight_layout()
    path = out / "quality_heatmaps.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_detection_heatmaps(summary: dict, out: Path) -> Path:
    variants = summary["scope"]["variants"]
    conditions = summary["scope"]["conditions"]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.4))
    for ax, channel in zip(axes, ["A", "A_T", "P"]):
        mat = [[summary["detection"][v][c][channel]["mean"] for c in conditions]
               for v in variants]
        im = heatmap(ax, mat, variants, conditions, f"Raw {channel} score (no threshold)",
                     -0.02, 1.02, fmt=".3f", cmap="viridis")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle("Formal 30 clips: raw detector responses by method × condition; NOT a decision", fontsize=12)
    fig.tight_layout()
    path = out / "detection_heatmaps.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_retention(summary: dict, out: Path) -> Path:
    variants = [v for v in summary["scope"]["variants"]]
    conditions = [c for c in summary["scope"]["conditions"] if c != "NA"]
    mat = np.full((len(variants), len(conditions)), np.nan)
    for i, v in enumerate(variants):
        base = summary["detection"][v]["NA"]["primary"]["mean"]
        if base is None or base < 0.2:
            continue
        for j, c in enumerate(conditions):
            val = summary["detection"][v][c]["primary"]["mean"]
            if val is not None:
                mat[i, j] = val / base
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    im = heatmap(ax, mat, variants, conditions,
                 "Primary raw-score retention vs NA (only NA >= 0.2)",
                 -0.1, 1.2, fmt=".2f", cmap="viridis")
    fig.colorbar(im, ax=ax, label="ratio to NA primary score", fraction=0.046, pad=0.02)
    fig.suptitle("Formal 30 clips: raw-score retention; low-NA methods are n/a and ratios are unstable near zero",
                 fontsize=10)
    fig.tight_layout()
    path = out / "robustness_retention.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_pesq_attacked(summary: dict, out: Path) -> Path:
    variants = [v for v in summary["scope"]["variants"] if v != "clean"]
    conditions = [c for c in summary["scope"]["conditions"] if c != "NA"]
    mat = [[summary["quality"][v][c]["vs_attacked_clean"]["pesq_wb"]["mean"]
            for c in conditions] for v in variants]
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    im = heatmap(ax, mat, variants, conditions,
                 "PESQ-WB vs attacked clean control (isolates watermark effect)",
                 1.0, 4.65, fmt=".2f", cmap="magma")
    fig.colorbar(im, ax=ax, label="PESQ-WB", fraction=0.046, pad=0.02)
    fig.suptitle("Formal 30 clips: quality contribution of each watermark under each attack", fontsize=11)
    fig.tight_layout()
    path = out / "pesq_vs_attacked_clean.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_success(summary: dict, out: Path) -> Path:
    variants = [v for v in summary["scope"]["variants"] if v != "clean"]
    conditions = summary["scope"]["conditions"]
    fig, axes = plt.subplots(1, 2, figsize=(19, 5.4))
    mat = [[summary["success_counts"][v][c]["presence_ge_0.5"] for c in conditions]
           for v in variants]
    im = heatmap(axes[0], mat, variants, conditions,
                 "Descriptive count: primary score >= 0.5 (out of 30)",
                 0, 30, fmt=".0f", cmap="viridis")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.02)
    mat2 = np.full((len(variants), len(conditions)), np.nan)
    for i, v in enumerate(variants):
        if v not in PAYLOAD_CHANNEL:
            continue
        for j, c in enumerate(conditions):
            val = summary["success_counts"][v][c]["payload_exact"]
            mat2[i, j] = np.nan if val is None else val
    im2 = heatmap(axes[1], mat2, variants, conditions,
                  "Descriptive count: exact 16-bit payload (out of 30)",
                  0, 30, fmt=".0f", cmap="viridis")
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.02)
    fig.suptitle("Formal 30 clips: uncalibrated pass counts; NOT TPR/FPR", fontsize=11)
    fig.tight_layout()
    path = out / "success_failure_counts.png"
    fig.savefig(path, dpi=155)
    plt.close(fig)
    return path


def fig_payload(summary: dict, out: Path) -> Path:
    conditions = summary["scope"]["conditions"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for ax, variant, key in [(axes[0], "A", "A_bit_acc"),
                             (axes[1], "A_T", "A_T_bit_acc")]:
        means = [summary["payload_detail"][variant][c]["mean"] for c in conditions]
        exact = [summary["payload_detail"][variant][c]["exact_count"] for c in conditions]
        x = np.arange(len(conditions))
        ax.bar(x, means, color="tab:blue" if variant == "A" else "tab:orange", alpha=0.8)
        ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="chance (0.5)")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(x)
        ax.set_xticklabels(conditions)
        ax.set_ylabel("mean 16-bit accuracy")
        ax.set_title(f"{variant}: payload bit accuracy (exact {sum(exact)}/{30 * len(conditions)})")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
        for xi, e in zip(x, exact):
            ax.text(xi, 0.03, f"{e}/30", ha="center", fontsize=8, color="white")
    fig.suptitle("A reconstructs its payload; A_T stays at chance (released step-600 decoder)",
                 fontsize=11)
    fig.tight_layout()
    path = out / "payload_accuracy.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_paired(summary: dict, out: Path) -> Path:
    labels = [p[2] for p in PAIRS]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.4), sharey=True)
    specs = [("snr_db", "SNR difference (dB)"),
             ("pesq_wb", "PESQ difference"),
             ("stoi", "STOI difference ×100"),
             ("primary", "Primary raw-score difference")]
    y = np.arange(len(labels))
    for ax, (metric, title) in zip(axes, specs):
        means, lows, highs = [], [], []
        for p in PAIRS:
            stat = summary["paired_effects_NA"][p[2]][metric]
            m = stat["mean"]
            if metric == "stoi" and m is not None:
                m, lo, hi = m * 100, stat["ci95_low"] * 100, stat["ci95_high"] * 100
            else:
                lo, hi = stat["ci95_low"], stat["ci95_high"]
            means.append(m)
            lows.append(lo)
            highs.append(hi)
        means = np.asarray(means, dtype=float)
        lows = np.asarray(lows, dtype=float)
        highs = np.asarray(highs, dtype=float)
        ax.errorbar(means, y, xerr=[means - lows, highs - means], fmt="o",
                    color="tab:blue", capsize=3)
        ax.axvline(0, color="black", linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Formal 30 clips, no attack: paired per-clip differences with 95% speaker-cluster bootstrap CI\n"
                 "positive = first method has a larger value; descriptive only", fontsize=10)
    fig.tight_layout()
    path = out / "paired_effects_NA.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_masknet(summary: dict, out: Path) -> Path:
    conditions = summary["scope"]["conditions"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ch_a = summary["masknet"]["channel_A"]["mean"]["mean"]
    ch_p = summary["masknet"]["channel_P"]["mean"]["mean"]
    axes[0].bar(["channel A", "channel P"], [ch_a, ch_p], color=["tab:blue", "tab:orange"], alpha=0.8)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("mean sigmoid mask across 30 clips")
    axes[0].set_title("Historical MaskNet masks saturate near 1")
    axes[0].grid(axis="y", alpha=0.3)
    for xi, v in enumerate([ch_a, ch_p]):
        axes[0].text(xi, 0.03, f"{v:.5f}", ha="center", fontsize=9, color="white")
    means = [summary["masknet"]["router_minus_parallel_db"][c]["mean"] for c in conditions]
    sds = [summary["masknet"]["router_minus_parallel_db"][c]["sd"] for c in conditions]
    x = np.arange(len(conditions))
    axes[1].bar(x, means, yerr=sds, color="tab:green", alpha=0.8, capsize=3)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(conditions)
    axes[1].set_ylabel("router − Parallel residual power (dB)")
    axes[1].set_title("Router output is far below the direct-add residual")
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("MaskNet_AT_P is the historical release router (near-identity), not paper MaskNet", fontsize=11)
    fig.tight_layout()
    path = out / "masknet_saturation.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_example(out: Path, records: list[dict]) -> Path | None:
    if not records:
        return None
    rec = records[0]
    base = RUN / "samples" / rec["sample"]["id"].replace(":", "_")
    variants = ["clean", "A", "P", "Parallel_A_P", "PA_TFM"]
    fig, axes = plt.subplots(2, len(variants), figsize=(20, 6.2))
    for j, v in enumerate(variants):
        path = base / "audio" / v / "NA.wav"
        if not path.exists():
            continue
        x, sr = sf.read(path, dtype="float32", always_2d=False)
        t = np.arange(len(x)) / sr
        axes[0, j].plot(t, x, linewidth=0.35, color="steelblue")
        axes[0, j].set_title(LABELS[v], fontsize=9)
        axes[0, j].set_xlim(0, t[-1])
        axes[0, j].set_ylim(-1.0, 1.0)
        axes[0, j].grid(alpha=0.2)
        axes[1, j].specgram(x, NFFT=512, Fs=sr, noverlap=384, cmap="magma",
                            vmin=-140, vmax=-20)
        axes[1, j].set_xlim(0, t[-1])
        axes[1, j].set_ylim(0, 8000)
        axes[0, j].set_ylabel("waveform" if j == 0 else "")
        axes[1, j].set_ylabel("Hz" if j == 0 else "")
        axes[1, j].set_xlabel("seconds")
    fig.suptitle(f"Formal example: {rec['sample']['id']} ({rec['sample']['duration_sec']} s), no attack",
                 fontsize=12)
    fig.tight_layout()
    path = out / "example_wave_spectrogram.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main() -> None:
    global RUN, OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=str(RUN))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    RUN = Path(args.run).resolve()
    OUT = Path(args.out).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)

    config, run, records = load_run(RUN)
    if len(records) != len(config["ids"]):
        print(f"[warn] {len(records)}/{len(config['ids'])} complete records; "
              "analysis is partial", flush=True)
    summary = summarize(records, config)
    summary["run_summary_counts"] = run.get("counts")
    summary["run_timing"] = run.get("timing")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    write_tables(summary, OUT)

    figures = [
        fig_quality_clean(summary, OUT / "figures"),
        fig_quality_heatmaps(summary, OUT / "figures"),
        fig_detection_heatmaps(summary, OUT / "figures"),
        fig_retention(summary, OUT / "figures"),
        fig_pesq_attacked(summary, OUT / "figures"),
        fig_success(summary, OUT / "figures"),
        fig_payload(summary, OUT / "figures"),
        fig_paired(summary, OUT / "figures"),
        fig_masknet(summary, OUT / "figures"),
        fig_example(OUT / "figures", records),
    ]
    figures = [p for p in figures if p is not None]
    manifest = {
        "schema": "a045.formal30.figures.v1",
        "source_run": display_path(RUN),
        "generated_at": utc_now(),
        "figures": [
            {"path": display_path(p), "sha256": sha256_file(p)}
            for p in figures
        ],
        "caveats": summary["caveats"],
    }
    (OUT / "figures.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    checksum_path = OUT / "checksums.sha256"
    entries = []
    for p in sorted(OUT.rglob("*")):
        if not p.is_file() or p.resolve() == checksum_path.resolve():
            continue
        entries.append(f"{sha256_file(p)}  {p.relative_to(OUT)}")
    checksum_path.write_text("\n".join(entries) + "\n")
    print(f"[out] {OUT}", flush=True)
    print(f"[n] {len(records)}/{len(config['ids'])} records", flush=True)


if __name__ == "__main__":
    main()