"""Figures and derived metrics for the A045 MaskNet(A,P) Phase 0/1 run.

Reads only the run directory produced by train_masknet_phase01.py.  All
plotted scores are raw; no threshold or TPR/FPR is computed.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]

CANDIDATES = [
    "clean", "Zero", "A_only", "P_only", "Parallel_A_P", "Fixed_0.5_0.5",
    "Fixed_0.75_0.25", "Fixed_0.25_0.75", "Fixed_silence_gate",
    "Learned_init", "Learned_final",
]
LABELS = {
    "clean": "clean", "Zero": "Zero", "A_only": "A only", "P_only": "P only",
    "Parallel_A_P": "Parallel", "Fixed_0.5_0.5": "Fixed .5/.5",
    "Fixed_0.75_0.25": "Fixed .75/.25", "Fixed_0.25_0.75": "Fixed .25/.75",
    "Fixed_silence_gate": "Silence gate", "Learned_init": "Learned init",
    "Learned_final": "Learned final",
}
COLORS = {
    "clean": "#9e9e9e", "Zero": "#bdbdbd", "A_only": "#1f77b4",
    "P_only": "#2ca02c", "Parallel_A_P": "#d62728", "Fixed_0.5_0.5": "#ff7f0e",
    "Fixed_0.75_0.25": "#bcbd22", "Fixed_0.25_0.75": "#17becf",
    "Fixed_silence_gate": "#8c564b", "Learned_init": "#9467bd",
    "Learned_final": "#e377c2",
}
PAIR_METRICS = [
    ("A_presence", "AudioSeal presence", 0.02),
    ("P_confidence_public", "PerTh public confidence", 0.02),
    ("A_bit_acc", "AudioSeal bit accuracy", 0.005),
    ("snr_db", "waveform SNR (dB)", -1.0),
    ("pesq_wb", "PESQ-WB", 0.1),
    ("stoi", "STOI", 0.01),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path):
    return json.loads(path.read_text())


def load_log(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            row = {}
            for key, value in raw.items():
                if key in {"step"}:
                    row[key] = int(float(value))
                elif value in {"", "None", "nan"}:
                    row[key] = float("nan")
                else:
                    row[key] = float(value)
            rows.append(row)
    return rows


def col(rows: list[dict], key: str) -> np.ndarray:
    return np.array([row.get(key, float("nan")) for row in rows], dtype=float)


def style(ax, title: str, xlabel: str = "", ylabel: str = "", grid: bool = True) -> None:
    ax.set_title(title, fontsize=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=8)
    if grid:
        ax.grid(alpha=0.25, linewidth=0.6)


def figure_losses(rows: list[dict], figdir: Path) -> None:
    steps = col(rows, "step")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    ax = axes[0, 0]
    ax.semilogy(steps, col(rows, "loss_total"), color="#111111", linewidth=1.6)
    style(ax, "Total loss (log scale)", "step", "loss")
    ax = axes[0, 1]
    for key, label, color in (
        ("loss_A", "AudioSeal BCE", "#1f77b4"),
        ("loss_P", "PerTh 1 - c", "#2ca02c"),
        ("loss_quiet", "quiet", "#ff7f0e"),
        ("loss_reg", "reg", "#9467bd"),
    ):
        ax.plot(steps, col(rows, key), label=label, linewidth=1.3, color=color)
    style(ax, "Detection / quiet / reg terms", "step", "loss")
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1, 0]
    ax.semilogy(steps, col(rows, "loss_wav_norm"), label="normalised", color="#d62728")
    ax.semilogy(steps, col(rows, "loss_wav_raw"), label="raw MSE", color="#7f7f7f")
    style(ax, "Waveform MSE (log scale)", "step", "MSE")
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1, 1]
    ax.plot(steps, col(rows, "loss_A") + col(rows, "loss_P"),
            color="#8c564b", linewidth=1.4)
    style(ax, "Combined detection loss (unweighted)", "step", "loss")
    fig.suptitle("Phase 1 training losses (single fixed batch, 400-step budget)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(figdir / "train_losses.png", dpi=160)
    plt.close(fig)


def figure_gradients(rows: list[dict], figdir: Path) -> None:
    steps = col(rows, "step")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    ax = axes[0, 0]
    ax.semilogy(steps, col(rows, "grad_norm_total"), color="#111111", linewidth=1.4)
    style(ax, "Total gradient norm (log scale)", "step", "norm")
    ax = axes[0, 1]
    ax.semilogy(steps, col(rows, "grad_norm_final_A"), label="A channel", color="#1f77b4")
    ax.semilogy(steps, col(rows, "grad_norm_final_P"), label="P channel", color="#2ca02c")
    style(ax, "Final-layer channel gradient norms", "step", "norm")
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1, 0]
    ax.plot(steps, col(rows, "lr"), color="#d62728")
    style(ax, "Learning rate (cosine)", "step", "lr")
    ax = axes[1, 1]
    ax.plot(steps, col(rows, "mask_corr_AP"), color="#9467bd")
    ax.axhline(0.0, color="black", linewidth=0.6, linestyle=":")
    style(ax, "Mean A/P mask correlation", "step", "Pearson r")
    fig.suptitle("Phase 1 optimisation diagnostics", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(figdir / "train_gradients.png", dpi=160)
    plt.close(fig)


def figure_masks(rows: list[dict], figdir: Path) -> None:
    steps = col(rows, "step")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    ax = axes[0, 0]
    for channel, color in (("A", "#1f77b4"), ("P", "#2ca02c")):
        mean = col(rows, f"mask_{channel}_mean")
        std = col(rows, f"mask_{channel}_std")
        ax.plot(steps, mean, color=color, label=f"m_{channel} mean")
        ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.18)
    ax.set_ylim(-0.02, 1.02)
    style(ax, "Mask mean and +/-1 std", "step", "mask")
    ax.legend(fontsize=7, frameon=False)
    ax = axes[0, 1]
    for channel, color in (("A", "#1f77b4"), ("P", "#2ca02c")):
        ax.plot(steps, col(rows, f"mask_{channel}_min"), color=color,
                linewidth=1.0, linestyle="--", label=f"m_{channel} min")
        ax.plot(steps, col(rows, f"mask_{channel}_max"), color=color,
                linewidth=1.0, linestyle="-", label=f"m_{channel} max")
    ax.set_ylim(-0.02, 1.02)
    style(ax, "Mask min / max", "step", "mask")
    ax.legend(fontsize=6, ncol=2, frameon=False)
    ax = axes[1, 0]
    ax.plot(steps, col(rows, "snr_db"), color="#d62728")
    style(ax, "Waveform SNR at the router output", "step", "dB")
    ax = axes[1, 1]
    ax.plot(steps, col(rows, "clip_fraction_pre"), label="pre-clip", color="#ff7f0e")
    ax.plot(steps, col(rows, "clip_fraction_after"), label="post-clip", color="#7f7f7f")
    style(ax, "Clipping fraction", "step", "fraction")
    ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Phase 1 mask behaviour and waveform statistics", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(figdir / "train_masks.png", dpi=160)
    plt.close(fig)


def figure_scores(rows: list[dict], figdir: Path) -> None:
    steps = col(rows, "step")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    ax = axes[0, 0]
    ax.plot(steps, col(rows, "A_presence"), color="#1f77b4")
    ax.set_ylim(0, 1.02)
    style(ax, "AudioSeal presence under training GN20", "step", "presence")
    ax = axes[0, 1]
    ax.plot(steps, col(rows, "A_bit_acc"), color="#ff7f0e")
    ax.set_ylim(0.4, 1.02)
    style(ax, "AudioSeal payload bit accuracy", "step", "accuracy")
    ax = axes[1, 0]
    ax.plot(steps, col(rows, "P_confidence_raw"), label="raw", color="#2ca02c")
    ax.plot(steps, col(rows, "P_confidence_clipped"), label="clipped [0,1]",
            color="#9467bd", linestyle="--")
    style(ax, "PerTh internal decoder confidence", "step", "confidence")
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1, 1]
    ax.plot(steps, col(rows, "noise_scale_mean"), color="#8c564b")
    style(ax, "Mean Gaussian noise scale (20 dB)", "step", "scale")
    fig.suptitle("Phase 1 detection scores during training", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(figdir / "train_scores.png", dpi=160)
    plt.close(fig)


def _summary_mean(summary: dict, set_name: str, condition: str,
                  candidate: str, metric: str):
    entry = summary.get(set_name, {}).get(condition, {}).get(candidate, {})
    value = entry.get(metric)
    return None if value is None else value["mean"]


def figure_baselines(summary: dict, set_name: str, condition: str,
                     metrics: list[tuple[str, str]], filename: str,
                     figdir: Path) -> None:
    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 4.2))
    if n == 1:
        axes = [axes]
    x = np.arange(len(CANDIDATES))
    colors = [COLORS[c] for c in CANDIDATES]
    for ax, (metric, title) in zip(axes, metrics):
        values = []
        for candidate in CANDIDATES:
            value = _summary_mean(summary, set_name, condition, candidate, metric)
            values.append(np.nan if value is None else value)
        ax.bar(x, values, color=colors, width=0.8)
        style(ax, title, "", "")
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[c] for c in CANDIDATES], rotation=60,
                           ha="right", fontsize=7)
        if metric in {"A_presence", "A_bit_acc", "P_confidence_public", "stoi"}:
            ax.set_ylim(0, 1.05)
    fig.suptitle(f"Baselines: {set_name}, {condition}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(figdir / filename, dpi=160)
    plt.close(fig)


def figure_mask_histograms(summary: dict, figdir: Path) -> None:
    hist = summary.get("mask_histograms", {})
    edges = np.array(hist.get("bins", {}).get("edges", []), dtype=float)
    if edges.size < 2:
        return
    centers = 0.5 * (edges[:-1] + edges[1:])
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for row, set_name in enumerate(("train", "validation")):
        for column, channel in enumerate(("A", "P")):
            ax = axes[row, column]
            for candidate, color in (("Learned_init", "#9467bd"),
                                     ("Learned_final", "#e377c2")):
                entry = hist.get("sets", {}).get(f"{set_name}:{candidate}")
                if not entry:
                    continue
                ax.plot(centers, entry[channel], label=candidate, color=color,
                        linewidth=1.6)
            style(ax, f"{set_name}: m_{channel} distribution", "mask value",
                  "density per bin")
            ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Mask histograms (40 bins, all evaluation clips)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(figdir / "mask_histograms.png", dpi=160)
    plt.close(fig)


def figure_paired(records: list[dict], summary: dict, figdir: Path) -> None:
    validation = [r for r in records if r["set"] == "validation" and r["condition"] == "clean"]
    by_id: dict[str, dict] = {}
    for row in validation:
        by_id.setdefault(row["sample_id"], {})[row["candidate"]] = row
    speakers = sorted({int(r["speaker_id"]) for r in validation})
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for ax, (metric, title, _) in zip(axes.flat, PAIR_METRICS):
        deltas, speaker_ids = [], []
        for candidates in by_id.values():
            if "Learned_final" not in candidates or "Parallel_A_P" not in candidates:
                continue
            left = candidates["Learned_final"].get(metric)
            right = candidates["Parallel_A_P"].get(metric)
            if left is None or right is None:
                continue
            deltas.append(float(left) - float(right))
            speaker_ids.append(int(candidates["Learned_final"]["speaker_id"]))
        if not deltas:
            style(ax, f"{title}: no data")
            continue
        deltas = np.asarray(deltas)
        rng = np.random.default_rng(20261127)
        jitter = rng.uniform(-0.16, 0.16, size=speaker_ids.__len__())
        xs = np.array([speakers.index(sid) for sid in speaker_ids], dtype=float) + jitter
        ax.scatter(xs, deltas, s=12, color="#1f77b4", alpha=0.75)
        ax.axhline(0.0, color="black", linewidth=0.8)
        margin = summary["equivalence_margins"]
        key = {"A_presence": "A_presence_mean_delta_min",
               "P_confidence_public": "P_confidence_mean_delta_min",
               "A_bit_acc": "A_bit_acc_delta_min",
               "snr_db": "snr_gain_db_min", "pesq_wb": "pesq_delta_min",
               "stoi": "stoi_delta_min"}[metric]
        ax.axhline(float(margin[key]), color="#d62728", linewidth=0.9,
                   linestyle="--", label="required lower bound")
        lower = summary["paired_validation_learned_final_minus_parallel"][metric][
            "speaker_cluster_bootstrap95"][0]
        ax.axhline(float(lower), color="#2ca02c", linewidth=0.9,
                   linestyle=":", label="cluster 2.5% lower")
        style(ax, f"{title}\nmean delta {deltas.mean():+.4f}", "validation speaker", "delta")
        ax.set_xticks(range(len(speakers)))
        ax.set_xticklabels([str(s) for s in speakers], fontsize=7)
        ax.legend(fontsize=6, frameon=False)
    fig.suptitle("Learned_final minus Parallel_A_P, validation clean (paired)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(figdir / "paired_validation_deltas.png", dpi=160)
    plt.close(fig)


def derived_metrics(rows: list[dict], summary: dict, meta: dict,
                   phase0: dict) -> dict:
    def last_mean(key, n=20):
        values = col(rows, key)[-n:]
        values = values[np.isfinite(values)]
        return float(values.mean()) if values.size else None

    def first_last(key):
        values = col(rows, key)
        finite = values[np.isfinite(values)]
        return (float(finite[0]) if finite.size else None,
                float(finite[-1]) if finite.size else None)

    losses = {}
    for key in ("loss_total", "loss_A", "loss_P", "loss_wav_norm", "loss_wav_raw",
                "loss_quiet", "loss_reg"):
        first, last = first_last(key)
        losses[key] = {"first": first, "last": last, "last20_mean": last_mean(key)}
    masks = {}
    for channel in ("A", "P"):
        masks[channel] = {
            "mean_last20": last_mean(f"mask_{channel}_mean"),
            "std_last20": last_mean(f"mask_{channel}_std"),
            "min_last20": last_mean(f"mask_{channel}_min"),
            "max_last20": last_mean(f"mask_{channel}_max"),
        }
    paired = summary.get("paired_validation_learned_final_minus_parallel", {})
    headline = {}
    for metric, _, _ in PAIR_METRICS:
        entry = paired.get(metric, {})
        headline[metric] = {
            "learned_mean": entry.get("learned_mean"),
            "parallel_mean": entry.get("parallel_mean"),
            "mean_delta": entry.get("mean_delta"),
            "speaker_cluster_lower": entry.get("speaker_cluster_bootstrap95", [None, None])[0],
            "passed": summary.get("equivalence_check", {}).get(metric, {}).get("passed"),
        }
    phase0_consistency = phase0.get("perth_consistency", {})
    return {
        "schema": "a045.masknet_ap.analysis.v1",
        "generated_at": utc_now(),
        "run": {
            "status": meta.get("status"),
            "phase0_pass": meta.get("phase0_pass"),
            "frozen_unchanged": meta.get("frozen_unchanged"),
            "optimizer_parameters_only_router": meta.get("optimizer", {}).get(
                "parameters_only_router"),
            "optimizer_overlaps_frozen": meta.get("optimizer", {}).get("overlaps_frozen"),
            "steps_completed": meta.get("training", {}).get("steps_completed"),
            "requested_steps": meta.get("training", {}).get("requested_steps"),
            "training_elapsed_sec": meta.get("training", {}).get("elapsed_sec"),
            "evaluation_elapsed_sec": meta.get("evaluation_elapsed_sec"),
            "total_elapsed_sec": meta.get("total_elapsed_sec"),
            "max_seconds_cap": meta.get("max_seconds_cap"),
            "wall_clock_under_cap": meta.get("wall_clock_under_cap"),
            "peak_rss_mb": meta.get("peak_rss_mb"),
            "router_init_state_sha256": meta.get("router_init_state_sha256"),
            "router_final_state_sha256": meta.get("router_final_state_sha256"),
            "router_state_changed": meta.get("router_init_state_sha256")
            != meta.get("router_final_state_sha256"),
            "test_used": meta.get("test_used"),
            "calibration_used": meta.get("calibration_used"),
            "official_weights_modified": meta.get("official_weights_modified"),
            "authors_masknet_used": meta.get("authors_masknet_used"),
        },
        "phase0_consistency": {
            "n_pairs": phase0_consistency.get("n_pairs"),
            "mean_abs": phase0_consistency.get("torchaudio_path_vs_public", {}).get("mean_abs"),
            "max_abs": phase0_consistency.get("torchaudio_path_vs_public", {}).get("max_abs"),
            "pearson_r": phase0_consistency.get("pearson_r"),
            "librosa_control_max_abs": phase0_consistency.get(
                "librosa_control_vs_public", {}).get("max_abs"),
            "passed": phase0_consistency.get("passed"),
            "A_waveform_grad_norm": phase0.get("gradient_checks", {}).get(
                "A_grad_wrt_waveform_norm"),
            "P_waveform_grad_norm": phase0.get("gradient_checks", {}).get(
                "P_grad_wrt_waveform_norm"),
            "final_channel_grads": phase0.get("gradient_checks", {}).get(
                "final_layer_channel_grad_norms"),
        },
        "training": {
            "steps_logged": len(rows),
            "losses": losses,
            "grad_norm_total_last20": last_mean("grad_norm_total"),
            "grad_norm_final_A_last20": last_mean("grad_norm_final_A"),
            "grad_norm_final_P_last20": last_mean("grad_norm_final_P"),
            "snr_db_last20": last_mean("snr_db"),
            "clip_fraction_pre_last20": last_mean("clip_fraction_pre"),
            "A_presence_last20": last_mean("A_presence"),
            "A_bit_acc_last20": last_mean("A_bit_acc"),
            "P_confidence_raw_last20": last_mean("P_confidence_raw"),
            "P_confidence_clipped_last20": last_mean("P_confidence_clipped"),
            "mask_corr_AP_last20": last_mean("mask_corr_AP"),
            "masks": masks,
        },
        "mask_degeneration": summary.get("mask_degeneration"),
        "equivalence_all_pass": summary.get("equivalence_all_pass"),
        "headline_validation_clean": headline,
        "summary": summary.get("summary"),
        "notes": [
            "All scores are raw; Phase 1 does not compute thresholds, TPR or FPR.",
            "The equivalence check uses the 2.5% lower bound of a speaker-cluster bootstrap over four validation speakers.",
            "This is a single-batch pilot with a self-designed router, not the authors' MaskNet or a paper-scale result.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rundir", default="evidence/bench/masknet_phase01")
    parser.add_argument("--figdir", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    rundir = REPO / args.rundir
    figdir = Path(args.figdir) if args.figdir else rundir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    rows = load_log(rundir / "train_log.csv")
    summary = load_json(rundir / "eval_summary.json")
    meta = load_json(rundir / "run_meta.json")
    phase0 = load_json(rundir / "phase0_checks.json")
    records = load_json(rundir / "eval_records.json")["records"]

    figure_losses(rows, figdir)
    figure_gradients(rows, figdir)
    figure_masks(rows, figdir)
    figure_scores(rows, figdir)
    summary_core = summary["summary"]
    figure_baselines(
        summary_core, "train", "clean",
        [("A_presence", "A presence"), ("A_bit_acc", "A bit accuracy"),
         ("P_confidence_public", "P public confidence"), ("snr_db", "SNR (dB)"),
         ("pesq_wb", "PESQ-WB"), ("stoi", "STOI")],
        "baselines_train_clean.png", figdir,
    )
    figure_baselines(
        summary_core, "validation", "clean",
        [("A_presence", "A presence"), ("A_bit_acc", "A bit accuracy"),
         ("P_confidence_public", "P public confidence"), ("snr_db", "SNR (dB)"),
         ("pesq_wb", "PESQ-WB"), ("stoi", "STOI")],
        "baselines_validation_clean.png", figdir,
    )
    figure_baselines(
        summary_core, "validation", "GN20",
        [("A_presence", "A presence"), ("A_bit_acc", "A bit accuracy"),
         ("P_confidence_public", "P public confidence")],
        "baselines_validation_gn20.png", figdir,
    )
    figure_baselines(
        summary_core, "train", "GN20",
        [("A_presence", "A presence"), ("A_bit_acc", "A bit accuracy"),
         ("P_confidence_public", "P public confidence")],
        "baselines_train_gn20.png", figdir,
    )
    figure_mask_histograms(summary, figdir)
    figure_paired(records, summary, figdir)

    analysis = derived_metrics(rows, summary, meta, phase0)
    out_path = Path(args.out) if args.out else rundir / "analysis_metrics.json"
    out_path.write_text(json.dumps(analysis, indent=2, ensure_ascii=False) + "\n")

    def fmt(value):
        return "null" if value is None else f"{value:.4f}"

    print(json.dumps({
        "status": analysis["run"]["status"],
        "steps": analysis["run"]["steps_completed"],
        "total_elapsed_sec": analysis["run"]["total_elapsed_sec"],
        "frozen_unchanged": analysis["run"]["frozen_unchanged"],
        "phase0_passed": analysis["phase0_consistency"]["passed"],
        "train_loss_first": analysis["training"]["losses"]["loss_total"]["first"],
        "train_loss_last": analysis["training"]["losses"]["loss_total"]["last"],
        "equivalence_all_pass": analysis["equivalence_all_pass"],
        "headline": {
            key: {
                "delta": None if entry["mean_delta"] is None else round(entry["mean_delta"], 5),
                "lower": None if entry["speaker_cluster_lower"] is None
                else round(entry["speaker_cluster_lower"], 5),
                "passed": entry["passed"],
            }
            for key, entry in analysis["headline_validation_clean"].items()
        },
        "figures": sorted(p.name for p in figdir.glob("*.png")),
    }, indent=2))


if __name__ == "__main__":
    main()