#!/usr/bin/env python3
"""Build smoke-test figures from evidence/bench/smoke/run.json.

Figures are descriptive only: no threshold is applied and no TPR/FPR is
claimed.  English labels are used deliberately to avoid missing CJK fonts.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
SMOKE = REPO / "evidence/bench/smoke"
OUT = SMOKE / "figures"
METHOD_ORDER = ["A", "A_T", "P", "Parallel_A_P", "PA_TFM", "Parallel_AT_P", "MaskNet_AT_P"]
PRIMARY = {
    "A": ("A",),
    "A_T": ("A_T",),
    "P": ("P",),
    "Parallel_A_P": ("A", "P"),
    "Parallel_AT_P": ("A_T", "P"),
    "PA_TFM": ("A", "P"),
    "MaskNet_AT_P": ("A_T", "P"),
}
LABELS = {
    "A": "A (official AudioSeal)",
    "A_T": "A_T (adapted AudioSeal)",
    "P": "P (PerTh confidence)",
    "Parallel_A_P": "Parallel A+P",
    "PA_TFM": "PA-TFM (independent impl.)",
    "Parallel_AT_P": "Parallel A_T+P (diag.)",
    "MaskNet_AT_P": "MaskNet A_T+P (historical)",
    "clean": "clean (no watermark)",
}
COLORS = plt.get_cmap("tab10")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mean_nan(values):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    return float(a.mean()) if a.size else float("nan")


def quality(rec, variant, cond, metric):
    if variant == "clean" and cond == "NA" and metric == "snr_db":
        return None  # identity path: SNR is numerical noise, not a quality result
    q = rec["variants"][variant]["quality_end_to_end"][cond]
    return q.get(metric)


def score(rec, variant, cond, channel):
    return rec["variants"][variant]["scores"][cond][channel]


def primary_score(rec, variant, cond):
    channels = PRIMARY[variant]
    return max(score(rec, variant, cond, c) for c in channels)


def fig_quality(run, out):
    samples = run["samples"]
    variants = run["config"]["variants"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    metrics = [("snr_db", "SNR vs original (dB)"),
               ("pesq_wb", "PESQ-WB vs original"),
               ("stoi", "STOI vs original")]
    x = np.arange(len(variants))
    for ax, (metric, title) in zip(axes, metrics):
        means, points = [], []
        for variant in variants:
            vals = [quality(rec, variant, "NA", metric) for rec in samples]
            means.append(mean_nan(vals))
            points.append(vals)
        ax.bar(x, means, color=[COLORS(i % 10) for i in range(len(variants))],
               alpha=0.75, edgecolor="black", linewidth=0.4)
        for xi, vals in zip(x, points):
            arr = np.asarray([v for v in vals if v is not None], dtype=float)
            if arr.size:
                ax.scatter(np.full(arr.size, xi) + np.linspace(-0.12, 0.12, arr.size),
                           arr, s=18, color="black", zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[v] for v in variants], rotation=35, ha="right", fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylim(0, 40)
    axes[1].set_ylim(1, 5)
    axes[2].set_ylim(0.95, 1.001)
    fig.suptitle("Smoke (n=5 clips): clean-condition quality; bars=mean, dots=clips", fontsize=12)
    fig.tight_layout()
    path = out / "quality_clean.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_scores(run, out):
    samples = run["samples"]
    variants = run["config"]["variants"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharex=True)
    x = np.arange(len(variants))
    for ax, channel in zip(axes, ["A", "A_T", "P"]):
        means, points = [], []
        for variant in variants:
            vals = [score(rec, variant, "NA", channel) for rec in samples]
            means.append(mean_nan(vals))
            points.append(vals)
        ax.bar(x, means, color=[COLORS(i % 10) for i in range(len(variants))],
               alpha=0.75, edgecolor="black", linewidth=0.4)
        for xi, vals in zip(x, points):
            arr = np.asarray(vals, dtype=float)
            ax.scatter(np.full(arr.size, xi) + np.linspace(-0.12, 0.12, arr.size),
                       arr, s=18, color="black", zorder=3)
        ax.set_ylim(-0.02, 1.05)
        ax.set_title(f"Raw {channel} score (no threshold)")
        ax.grid(axis="y", alpha=0.3)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[v] for v in variants], rotation=35, ha="right", fontsize=8)
    fig.suptitle("Smoke (n=5 clips), clean condition: raw detector responses; no decision rule applied", fontsize=12)
    fig.tight_layout()
    path = out / "scores_clean.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_robustness(run, out):
    samples = run["samples"]
    conditions = [c for c in run["config"]["conditions"] if c != "NA"]
    abs_mat = np.zeros((len(METHOD_ORDER), len(conditions)))
    ret_mat = np.full((len(METHOD_ORDER), len(conditions)), np.nan)
    for i, variant in enumerate(METHOD_ORDER):
        base = mean_nan([primary_score(rec, variant, "NA") for rec in samples])
        for j, cond in enumerate(conditions):
            value = mean_nan([primary_score(rec, variant, cond) for rec in samples])
            abs_mat[i, j] = value
            if base >= 0.2:
                ret_mat[i, j] = value / base
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2))
    im0 = axes[0].imshow(abs_mat, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    axes[0].set_title("Absolute raw primary score (mean of 5 clips)\n"
                      "primary = A, A_T, P, or max(A,P)/max(A_T,P); NOT a decision")
    for i in range(abs_mat.shape[0]):
        for j in range(abs_mat.shape[1]):
            axes[0].text(j, i, f"{abs_mat[i, j]:.3f}", ha="center", va="center",
                         color="white" if abs_mat[i, j] < 0.65 else "black", fontsize=9)
    im1 = axes[1].imshow(np.ma.masked_invalid(ret_mat), cmap="viridis",
                         aspect="auto", vmin=0, vmax=1.2)
    axes[1].set_title("Retention vs clean, only where clean score >= 0.2\n"
                      "low-score methods are n/a; ratio is unstable near zero")
    for i in range(ret_mat.shape[0]):
        for j in range(ret_mat.shape[1]):
            text = "n/a" if np.isnan(ret_mat[i, j]) else f"{ret_mat[i, j]:.2f}"
            axes[1].text(j, i, text, ha="center", va="center",
                         color="black" if np.isnan(ret_mat[i, j]) else
                         ("white" if ret_mat[i, j] < 0.65 else "black"), fontsize=9)
    for ax in axes:
        ax.set_xticks(np.arange(len(conditions)))
        ax.set_xticklabels(conditions)
        ax.set_yticks(np.arange(len(METHOD_ORDER)))
        ax.set_yticklabels([LABELS[v] for v in METHOD_ORDER], fontsize=8)
    fig.colorbar(im0, ax=axes[0], label="raw score", fraction=0.046, pad=0.02)
    fig.colorbar(im1, ax=axes[1], label="ratio to clean (clipped at 1.2)",
                 fraction=0.046, pad=0.02)
    fig.suptitle("Single-attack smoke summary: raw score retention is only meaningful above the noise floor",
                 fontsize=11)
    fig.tight_layout()
    path = out / "robustness_scores.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    if (out / "robustness_retention.png").exists():
        (out / "robustness_retention.png").unlink()
    return path


def fig_quality_attacked(run, out):
    samples = run["samples"]
    conditions = [c for c in run["config"]["conditions"] if c != "NA"]
    mat = np.zeros((len(METHOD_ORDER), len(conditions)))
    for i, variant in enumerate(METHOD_ORDER):
        for j, cond in enumerate(conditions):
            vals = []
            for rec in samples:
                q = rec["variants"][variant]["quality_vs_attacked_clean"].get(cond)
                vals.append(q.get("pesq_wb") if q else None)
            mat[i, j] = mean_nan(vals)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    im = ax.imshow(mat, cmap="magma", aspect="auto", vmin=1.0, vmax=4.65)
    ax.set_xticks(np.arange(len(conditions)))
    ax.set_xticklabels(conditions)
    ax.set_yticks(np.arange(len(METHOD_ORDER)))
    ax.set_yticklabels([LABELS[v] for v in METHOD_ORDER])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                    color="white" if mat[i, j] < 3.5 else "black", fontsize=9)
    ax.set_title("PESQ-WB of attacked watermarked audio against attacked clean control\n"
                 "isolates watermark contribution under each condition (n=5)", fontsize=10)
    fig.colorbar(im, ax=ax, label="PESQ-WB")
    fig.tight_layout()
    path = out / "pesq_vs_attacked_clean.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_residual(run, out):
    sample = run["samples"][0]
    variants = ["A", "P", "PA_TFM"]
    fig, axes = plt.subplots(2, len(variants), figsize=(15, 5.6))
    clean_path = REPO / sample["variants"]["clean"]["audio"]["NA"]["path"]
    clean, sr = sf.read(clean_path, dtype="float32", always_2d=False)
    for j, variant in enumerate(variants):
        path = REPO / sample["variants"][variant]["audio"]["NA"]["path"]
        wm, _ = sf.read(path, dtype="float32", always_2d=False)
        n = min(len(clean), len(wm))
        residual = wm[:n] - clean[:n]
        t = np.arange(n) / sr
        axes[0, j].plot(t, residual * 1000, linewidth=0.35, color="darkorange")
        axes[0, j].set_title(f"{LABELS[variant]} residual", fontsize=9)
        axes[0, j].set_xlim(0, t[-1])
        axes[0, j].set_ylabel("residual (x1000)" if j == 0 else "")
        axes[0, j].grid(alpha=0.2)
        axes[1, j].specgram(residual, NFFT=512, Fs=sr, noverlap=384, cmap="magma")
        axes[1, j].set_xlim(0, t[-1])
        axes[1, j].set_ylim(0, 8000)
        axes[1, j].set_ylabel("Hz" if j == 0 else "")
        axes[1, j].set_xlabel("seconds")
    fig.suptitle(f"Residual example: {sample['id']}; "
                 "A/P/PA-TFM residual waveforms and spectra, no attack", fontsize=10)
    fig.tight_layout()
    path = out / "example_residual_spectrogram.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def fig_example(run, out):
    sample = run["samples"][0]
    variants = ["clean", "A", "P", "Parallel_A_P", "PA_TFM"]
    fig, axes = plt.subplots(2, len(variants), figsize=(20, 6.2))
    for j, variant in enumerate(variants):
        path = REPO / sample["variants"][variant]["audio"]["NA"]["path"]
        x, sr = sf.read(path, dtype="float32", always_2d=False)
        t = np.arange(len(x)) / sr
        axes[0, j].plot(t, x, linewidth=0.35, color="steelblue")
        axes[0, j].set_title(LABELS[variant], fontsize=9)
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
    fig.suptitle(f"Real audio example: {sample['id']} ({sample['duration_sec']} s, {sample['gender']}), no attack",
                 fontsize=12)
    fig.tight_layout()
    path = out / "example_wave_spectrogram.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def fig_mask(out):
    identity_path = REPO / "evidence/bench/method_identity.json"
    identity = json.loads(identity_path.read_text())
    rows = identity["dynamic_mask_checks"]
    short = [row["sample"].split(":", 1)[1] for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, channel, key, lo, hi in zip(
            axes[:2], ["A", "P"], ["mask_channel_A", "mask_channel_P"],
            [0.94, 0.998], [1.003, 1.001]):
        for i, row in enumerate(rows):
            stats = row["MaskNet_AT_P"][key]
            ax.vlines(i, stats["p10"], stats["p90"], color="tab:blue", linewidth=6, alpha=0.5)
            ax.scatter([i], [stats["mean"]], color="tab:red", zorder=3, label="mean" if i == 0 else None)
            ax.text(i, lo + 0.78 * (hi - lo), f"{stats['mean']:.6f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(short, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(lo, hi)
        ax.set_xlim(-0.6, len(rows) - 0.4)
        ax.set_ylabel(f"channel {channel} mask value")
        ax.set_title(f"MaskNet channel {channel}: p10-p90 range and mean (3 clips)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)
    axes[2].bar(range(len(rows)),
                [row["MaskNet_AT_P"]["difference_power_db_vs_parallel_residual"] for row in rows],
                color="tab:green", alpha=0.8)
    axes[2].set_xticks(range(len(rows)))
    axes[2].set_xticklabels(short, rotation=20, ha="right", fontsize=8)
    axes[2].set_ylabel("difference power vs Parallel residual (dB)")
    axes[2].set_title("Router output is -61 to -70 dB from direct addition")
    axes[2].grid(axis="y", alpha=0.25)
    fig.suptitle("Historical MaskNet on real speech: sigmoid masks saturate near 1 (near-identity routing)", fontsize=11)
    fig.tight_layout()
    path = out / "masknet_saturation.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    if (out / "masknet_saturation_summary.png").exists():
        (out / "masknet_saturation_summary.png").unlink()
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    run = json.loads((SMOKE / "run.json").read_text())
    paths = [
        fig_quality(run, OUT),
        fig_scores(run, OUT),
        fig_robustness(run, OUT),
        fig_quality_attacked(run, OUT),
        fig_example(run, OUT),
        fig_residual(run, OUT),
        fig_mask(OUT),
    ]
    captions = {
        "quality_clean.png": "Clean-condition SNR/PESQ/STOI by method; no threshold.",
        "scores_clean.png": "Raw A/A_T/P scores by method; no decision rule.",
        "robustness_scores.png": "Absolute and relative primary-score behavior under single attacks.",
        "pesq_vs_attacked_clean.png": "PESQ vs attacked clean control, isolating watermark effect.",
        "example_wave_spectrogram.png": "Waveform/spectrogram example for one real clip.",
        "example_residual_spectrogram.png": "A/P/PA-TFM residual waveforms and spectra for one clip.",
        "masknet_saturation.png": "Historical MaskNet mask summary showing saturation.",
    }
    manifest = {
        "schema": "a045.smoke.figures.v1",
        "source_run": str((SMOKE / "run.json").relative_to(REPO)),
        "figures": [
            {"path": str(p.relative_to(REPO)), "sha256": sha256_file(p),
             "caption": captions[p.name]}
            for p in paths
        ],
        "caveats": [
            "Descriptive only; n=5 clips from 5 test speakers.",
            "No threshold is applied; no TPR/FPR claim.",
            "MaskNet is the historical release router, not paper-validated weights.",
            "Primary-score retention uses max(A,P) or max(A_T,P) for dual systems; not a calibrated decision.",
        ],
    }
    (SMOKE / "figures.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()