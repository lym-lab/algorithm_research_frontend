"""Figures and derived metrics for the A045 MaskNet Phase 1b run.

Reads only the run directory produced by run_masknet_phase1b.py.  All scores
are raw; no threshold or TPR/FPR is computed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
TERMS = ("A", "P", "wav", "quiet", "reg")
TERM_LABELS = {
    "A": "L_A", "P": "L_P", "wav": "L_wav", "quiet": "L_quiet",
    "reg": "L_reg", "min": "L_min", "detection": "L_det",
}
VARIANT_COLORS = {
    "control_300": "#4c72b0", "det_norm": "#dd8452", "balance_p8": "#55a868",
    "init_lr": "#c44e52", "min_floor": "#8172b3",
}
BASELINE_METRICS = [
    ("A_presence", "A presence"), ("A_bit_acc", "A bit accuracy"),
    ("P_confidence_public", "P public confidence"), ("snr_db", "SNR (dB)"),
    ("pesq_wb", "PESQ-WB"), ("stoi", "STOI"),
]
MARGIN_METRICS = [
    ("A_presence", "A presence"), ("P_confidence_public", "P public"),
    ("A_bit_acc", "A bit accuracy"), ("snr_db", "SNR (dB)"),
    ("pesq_wb", "PESQ-WB"), ("stoi", "STOI"),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path):
    return json.loads(path.read_text())


def load_log(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            row = {}
            for key, value in raw.items():
                if key == "step":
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


def save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def figure_stage11_gradients(init: dict, final: dict, figdir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    terms = [term for term in TERMS if term in init["loss_values"]]
    x = np.arange(len(terms))
    width = 0.38
    for offset, (diag, label, color) in enumerate((
        (init, "Stage 11 init", "#4c72b0"), (final, "Stage 11 final", "#c44e52"),
    )):
        values = [diag["mask_gradients"]["A"][term]["norm"] for term in terms]
        axes[0].bar(x + (offset - 0.5) * width, np.maximum(values, 1e-12),
                    width, label=label, color=color, alpha=0.85)
        values_p = [diag["mask_gradients"]["P"][term]["norm"] for term in terms]
        axes[1].bar(x + (offset - 0.5) * width, np.maximum(values_p, 1e-12),
                    width, label=label, color=color, alpha=0.85)
    for ax, title in ((axes[0], "mask m_A: raw per-term gradient norm"),
                      (axes[1], "mask m_P: raw per-term gradient norm")):
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([TERM_LABELS[t] for t in terms])
        style(ax, title, ylabel="L2 norm")
        ax.legend(fontsize=7)
    shares = {}
    for label, diag in (("init", init), ("final", final)):
        weighted = diag["parameter_gradients_weighted"]
        shares[label] = [
            weighted.get(term, {}).get("relative_contribution") or 0.0
            for term in terms
        ]
    x2 = np.arange(len(terms))
    axes[2].bar(x2 - width / 2, shares["init"], width, label="init", color="#4c72b0")
    axes[2].bar(x2 + width / 2, shares["final"], width, label="final", color="#c44e52")
    axes[2].set_xticks(x2)
    axes[2].set_xticklabels([TERM_LABELS[t] for t in terms])
    axes[2].set_ylim(0, 1)
    style(axes[2], "weighted share of full router gradient", ylabel="share")
    axes[2].legend(fontsize=7)
    return save(fig, figdir / "stage11_gradient_diagnostics.png")


def figure_channel_ratio(init: dict, final: dict, figdir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    labels = []
    values = []
    for name, diag in (("init", init), ("final", final)):
        raw = diag["parameter_gradients_raw"]
        a = raw["A"]["final_weight_A_norm"] or 0.0
        p = raw["P"]["final_weight_P_norm"] or 0.0
        labels.append(name)
        values.append((a, p))
    x = np.arange(len(labels))
    width = 0.35
    axes[0].bar(x - width / 2, [np.maximum(v[0], 1e-12) for v in values], width,
                label="A loss on A channel", color="#1f77b4")
    axes[0].bar(x + width / 2, [np.maximum(v[1], 1e-12) for v in values], width,
                label="P loss on P channel", color="#2ca02c")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    style(axes[0], "final-layer detection gradient norms", ylabel="L2 norm")
    axes[0].legend(fontsize=7)
    ratios = []
    for diag in (init, final):
        raw = diag["parameter_gradients_raw"]
        a = raw["A"]["final_weight_A_norm"] or 0.0
        p = raw["P"]["final_weight_P_norm"] or 0.0
        ratios.append(p / a if a else 0.0)
    axes[1].bar(labels, ratios, color=["#4c72b0", "#c44e52"])
    axes[1].axhline(1.0, color="k", linestyle="--", linewidth=0.8)
    style(axes[1], "ratio: P-on-P / A-on-A", ylabel="ratio")
    for index, value in enumerate(ratios):
        axes[1].text(index, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    return save(fig, figdir / "channel_gradient_ratio.png")


def _scan_matrix(scan: dict, condition: str, key: str):
    levels = [float(v) for v in scan["grid_levels"]]
    alpha_values = levels
    beta_values = levels
    matrix = np.full((len(beta_values), len(alpha_values)), np.nan)
    for entry in scan["summary"]:
        if entry["condition"] != condition or entry.get(key) is None:
            continue
        i = alpha_values.index(entry["alpha"])
        j = beta_values.index(entry["beta"])
        matrix[j, i] = entry[key]
    return alpha_values, beta_values, matrix


def figure_scan_tradeoff(scan: dict, figdir: Path) -> Path:
    rows = [entry for entry in scan["summary"] if entry["condition"] == "clean"]
    snr = np.array([entry["snr_db_mean"] if entry["snr_db_mean"] is not None else np.nan
                    for entry in rows])
    a_pres = np.array([entry["A_presence_mean"] for entry in rows])
    p_pub = np.array([entry["P_public_mean"] for entry in rows])
    parallel = scan["parallel_reference"]
    bounds = scan["feasibility_bounds"]
    selected = scan["selected_point"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
    selected_entry = next(
        (entry for entry in rows
         if entry["alpha"] == selected["alpha"] and entry["beta"] == selected["beta"]),
        None,
    )
    sc0 = axes[0].scatter(snr, a_pres, c=p_pub, cmap="viridis", s=26)
    axes[0].scatter([parallel["snr_db_mean"]], [parallel["A_presence_mean"]],
                    marker="*", s=180, color="#d62728", label="Parallel")
    if selected_entry is not None and selected_entry["snr_db_mean"] is not None:
        axes[0].scatter([selected_entry["snr_db_mean"]], [selected_entry["A_presence_mean"]],
                        facecolors="none", edgecolors="#d62728", s=150, linewidth=1.5,
                        label=f"selected a={selected['alpha']:.3f} b={selected['beta']:.3f}")
    axes[0].axhline(bounds["A_presence_min"], color="gray", linestyle=":", linewidth=0.9)
    style(axes[0], "clean scan: A presence vs SNR", "SNR (dB)", "A presence")
    fig.colorbar(sc0, ax=axes[0], label="P public")
    axes[0].legend(fontsize=7)
    sc1 = axes[1].scatter(snr, p_pub, c=a_pres, cmap="plasma", s=26)
    axes[1].scatter([parallel["snr_db_mean"]], [parallel["P_public_mean"]],
                    marker="*", s=180, color="#d62728", label="Parallel")
    axes[1].axhline(bounds["P_public_min"], color="gray", linestyle=":", linewidth=0.9)
    style(axes[1], "clean scan: P public vs SNR", "SNR (dB)", "P public")
    fig.colorbar(sc1, ax=axes[1], label="A presence")
    axes[1].legend(fontsize=7)
    feasible = scan["feasible_points"]
    sc2 = axes[2].scatter(a_pres, p_pub, c=snr, cmap="cividis", s=26)
    if feasible:
        axes[2].scatter([entry["A_presence_mean"] for entry in feasible],
                        [entry["P_public_mean"] for entry in feasible],
                        facecolors="none", edgecolors="#d62728", s=90,
                        linewidth=1.4, label="feasible")
    axes[2].scatter([parallel["A_presence_mean"]], [parallel["P_public_mean"]],
                    marker="*", s=180, color="#d62728", label="Parallel")
    axes[2].axvline(bounds["A_presence_min"], color="gray", linestyle=":", linewidth=0.9)
    axes[2].axhline(bounds["P_public_min"], color="gray", linestyle=":", linewidth=0.9)
    style(axes[2], "clean scan: detection trade-off", "A presence", "P public")
    fig.colorbar(sc2, ax=axes[2], label="SNR (dB)")
    axes[2].legend(fontsize=7)
    return save(fig, figdir / "scan_tradeoff.png")


def figure_scan_heatmaps(scan: dict, figdir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    specs = [
        ("A_presence_mean", "clean A presence"),
        ("P_public_mean", "clean P public"),
        ("snr_db_mean", "clean SNR (dB)"),
    ]
    for ax, (key, title) in zip(axes.flatten()[:3], specs):
        alphas, betas, matrix = _scan_matrix(scan, "clean", key)
        image = ax.imshow(matrix, origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(alphas)))
        ax.set_xticklabels([f"{v:g}" for v in alphas], rotation=45, fontsize=7)
        ax.set_yticks(range(len(betas)))
        ax.set_yticklabels([f"{v:g}" for v in betas], fontsize=7)
        style(ax, title, "alpha (m_A)", "beta (m_P)", grid=False)
        fig.colorbar(image, ax=ax, fraction=0.046)
        for entry in scan["feasible_points"]:
            i = alphas.index(entry["alpha"])
            j = betas.index(entry["beta"])
            ax.scatter([i], [j], marker="s", facecolors="none",
                       edgecolors="#d62728", s=60, linewidth=1.2)
    feasibility = np.zeros((len(scan["grid_levels"]), len(scan["grid_levels"])))
    alphas = [float(v) for v in scan["grid_levels"]]
    for entry in scan["feasible_points"]:
        feasibility[alphas.index(entry["beta"]), alphas.index(entry["alpha"])] = 1.0
    ax = axes.flatten()[3]
    image = ax.imshow(feasibility, origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(range(len(alphas)))
    ax.set_xticklabels([f"{v:g}" for v in alphas], rotation=45, fontsize=7)
    ax.set_yticks(range(len(alphas)))
    ax.set_yticklabels([f"{v:g}" for v in alphas], fontsize=7)
    style(ax, f"pre-registered feasibility (n={len(scan['feasible_points'])})",
          "alpha (m_A)", "beta (m_P)", grid=False)
    fig.colorbar(image, ax=ax, fraction=0.046)
    return save(fig, figdir / "scan_heatmaps.png")


def figure_variant_curves(logs: dict[str, list[dict]], figdir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for name, rows in logs.items():
        if not rows:
            continue
        color = VARIANT_COLORS.get(name, None)
        steps = col(rows, "step")
        axes[0, 0].plot(steps, col(rows, "loss_A"), color=color, label=name, linewidth=1.3)
        axes[0, 1].plot(steps, col(rows, "loss_P"), color=color, label=name, linewidth=1.3)
        axes[1, 0].plot(steps, col(rows, "mask_A_mean"), color=color, label=name, linewidth=1.3)
        axes[1, 1].plot(steps, col(rows, "mask_P_mean"), color=color, label=name, linewidth=1.3)
    for ax, title in ((axes[0, 0], "AudioSeal BCE (L_A)"),
                      (axes[0, 1], "PerTh loss (L_P = 1 - c_P)"),
                      (axes[1, 0], "train mask m_A mean"),
                      (axes[1, 1], "train mask m_P mean")):
        style(ax, title, "step")
        ax.legend(fontsize=7)
    return save(fig, figdir / "variant_training_curves.png")


def figure_variant_gradients(logs: dict[str, list[dict]], figdir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for name, rows in logs.items():
        if not rows:
            continue
        color = VARIANT_COLORS.get(name, None)
        steps = col(rows, "step")
        axes[0].plot(steps, np.maximum(col(rows, "grad_norm_final_A"), 1e-12),
                     color=color, label=name, linewidth=1.3)
        axes[1].plot(steps, np.maximum(col(rows, "grad_norm_final_P"), 1e-12),
                     color=color, label=name, linewidth=1.3)
    for ax, title in ((axes[0], "final-layer A row gradient norm"),
                      (axes[1], "final-layer P row gradient norm")):
        ax.set_yscale("log")
        style(ax, title, "step", "norm")
        ax.legend(fontsize=7)
    return save(fig, figdir / "variant_channel_gradients.png")


def figure_variant_masks(variant_summaries: dict[str, dict], figdir: Path) -> Path:
    names = [name for name, summary in variant_summaries.items()
             if summary and "mask_histograms" in summary]
    if not names:
        return None
    fig, axes = plt.subplots(len(names), 2, figsize=(10, 1.9 * len(names)), squeeze=False)
    for row_index, name in enumerate(names):
        summary = variant_summaries[name]
        histogram = summary["mask_histograms"]["candidates"]["Learned_final"]
        edges = summary["mask_histograms"]["bins"]["edges"]
        centers = (np.array(edges[:-1]) + np.array(edges[1:])) / 2
        for channel, column in (("A", 0), ("P", 1)):
            axes[row_index, column].bar(
                centers, histogram[channel], width=1 / 40,
                color="#4c72b0" if channel == "A" else "#2ca02c", alpha=0.85,
            )
            style(axes[row_index, column],
                  f"{name}: validation m_{channel}",
                  "mask value", "density", grid=False)
            axes[row_index, column].set_ylim(bottom=0)
    return save(fig, figdir / "variant_validation_masks.png")


def figure_validation_comparison(baseline: dict, variant_summaries: dict,
                                 scan_point: dict, figdir: Path) -> Path:
    names = []
    entries = {}
    for candidate in ("Parallel_A_P", "A_only", "P_only",
                      f"Fixed_scan_{scan_point['alpha']:.3f}_{scan_point['beta']:.3f}"):
        if candidate in baseline:
            names.append(candidate)
            entries[candidate] = baseline[candidate]
    for name, summary in variant_summaries.items():
        if not summary or "clean" not in summary:
            continue
        learned = summary["clean"].get("Learned_final")
        if learned:
            names.append(f"{name}:final")
            entries[f"{name}:final"] = learned
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (metric, label) in zip(axes.flatten(), BASELINE_METRICS):
        values = [entries[name].get(metric, {}).get("mean", np.nan) for name in names]
        colors = ["#d62728" if name.startswith("Parallel") else
                  "#8c564b" if name.startswith(("A_only", "P_only")) else
                  "#7f7f7f" if name.startswith("Fixed") else
                  VARIANT_COLORS.get(name.split(":")[0], "#9467bd")
                  for name in names]
        ax.bar(range(len(names)), values, color=colors)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=55, ha="right", fontsize=7)
        style(ax, label)
        if metric in {"A_presence", "P_confidence_public", "A_bit_acc", "stoi"}:
            ax.set_ylim(0, 1.05)
    return save(fig, figdir / "validation_comparison.png")


def figure_screening(screening: dict, figdir: Path) -> Path:
    variants = list(screening["variants"])
    checks = ("S1", "S2", "S3", "S4", "S5", "S6")
    matrix = np.full((len(variants), len(checks)), np.nan)
    for i, name in enumerate(variants):
        entry = screening["variants"][name]
        if entry.get("skipped"):
            continue
        for j, key in enumerate(checks):
            matrix[i, j] = 1.0 if entry["screening"]["checks"][key] else 0.0
    fig, ax = plt.subplots(figsize=(7.5, 0.7 * len(variants) + 1.8))
    image = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(checks)))
    ax.set_xticklabels(checks)
    ax.set_yticks(range(len(variants)))
    ax.set_yticklabels([f"{name} ({'PASS' if screening['variants'][name].get('passed') else 'fail'})"
                        for name in variants], fontsize=8)
    for i in range(len(variants)):
        for j in range(len(checks)):
            value = matrix[i, j]
            text = "skip" if np.isnan(value) else ("pass" if value else "fail")
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="black" if np.isnan(value) else "white" if value == 0 else "black")
    style(ax, f"Phase 1b screening (decision: {screening['decision']})", grid=False)
    fig.colorbar(image, ax=ax, fraction=0.03, ticks=[0, 1]).set_ticklabels(["fail", "pass"])
    return save(fig, figdir / "screening_matrix.png")


def figure_margins(variant_summaries: dict[str, dict], figdir: Path) -> Path:
    names = [name for name, summary in variant_summaries.items()
             if summary and summary.get("margins_vs_parallel")]
    if not names:
        return None
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.5))
    for ax, (metric, label) in zip(axes.flatten(), MARGIN_METRICS):
        for index, name in enumerate(names):
            entry = variant_summaries[name]["margins_vs_parallel"].get(metric)
            if not entry or entry.get("mean_delta") is None:
                continue
            low, high = entry["speaker_cluster_bootstrap95"]
            if low is None or high is None:
                continue
            color = VARIANT_COLORS.get(name, "#9467bd")
            ax.errorbar(
                [entry["mean_delta"]], [index],
                xerr=[[entry["mean_delta"] - low], [high - entry["mean_delta"]]],
                fmt="o", color=color, capsize=3, markersize=5, linewidth=1.2,
            )
            ax.axvline(entry["required_lower_bound"], color="gray",
                       linestyle="--", linewidth=0.8)
        ax.axvline(0, color="black", linewidth=0.6, alpha=0.5)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        style(ax, f"{label}: delta vs Parallel (95% speaker cluster)", grid=True)
    return save(fig, figdir / "variant_margins.png")


def training_headline(rows: list[dict]) -> dict:
    if not rows:
        return {"n_steps": 0}
    def summarize(key):
        values = col(rows, key)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return {"first": None, "last": None, "min": None, "max": None}
        return {
            "first": float(finite[0]),
            "last": float(finite[-1]),
            "min": float(finite.min()),
            "max": float(finite.max()),
        }
    return {
        "n_steps": len(rows),
        "losses": {key: summarize(key) for key in
                   ("loss_total", "loss_A", "loss_P", "loss_wav_norm",
                    "loss_quiet", "loss_reg", "loss_min")},
        "mask_A_mean": summarize("mask_A_mean"),
        "mask_P_mean": summarize("mask_P_mean"),
        "mask_A_std": summarize("mask_A_std"),
        "mask_P_std": summarize("mask_P_std"),
        "final_channel_grad_A": summarize("grad_norm_final_A"),
        "final_channel_grad_P": summarize("grad_norm_final_P"),
        "snr_db": summarize("snr_db"),
    }


def h3_diagnostics(rows: list[dict]) -> dict:
    if not rows:
        return {"available": False}
    def window(key, low, high):
        values = [row[key] for row in rows
                  if low <= row["step"] <= high and np.isfinite(row.get(key, np.nan))]
        return float(np.mean(values)) if values else None
    p_grad_start = window("grad_norm_final_P", 0, 20)
    p_grad_mid = window("grad_norm_final_P", 40, 60)
    p_grad_end = window("grad_norm_final_P", max(0, rows[-1]["step"] - 20), rows[-1]["step"])
    a_grad_start = window("grad_norm_final_A", 0, 20)
    a_grad_mid = window("grad_norm_final_A", 40, 60)
    ratio_mid = (None if (p_grad_start in (None, 0.0) or p_grad_mid is None)
                 else p_grad_mid / p_grad_start)
    ratio_end = (None if (p_grad_start in (None, 0.0) or p_grad_end is None)
                 else p_grad_end / p_grad_start)
    return {
        "available": True,
        "P_grad_mean_steps_0_20": p_grad_start,
        "P_grad_mean_steps_40_60": p_grad_mid,
        "P_grad_mean_last_20": p_grad_end,
        "P_grad_mid_over_start": ratio_mid,
        "P_grad_end_over_start": ratio_end,
        "P_grad_drop_10x_by_steps_40_60": bool(ratio_mid is not None and ratio_mid <= 0.1),
        "P_grad_drop_10x_at_end": bool(ratio_end is not None and ratio_end <= 0.1),
        "A_grad_mean_steps_0_20": a_grad_start,
        "A_grad_mean_steps_40_60": a_grad_mid,
        "mask_P_std_step_0": rows[0].get("mask_P_std"),
        "mask_P_std_step_50": window("mask_P_std", 45, 55),
        "mask_P_std_last": rows[-1].get("mask_P_std"),
        "mask_A_mean_last": rows[-1].get("mask_A_mean"),
        "mask_P_mean_last": rows[-1].get("mask_P_mean"),
        "last_step": rows[-1]["step"],
    }


def h1_h2_diagnostics(init: dict, final: dict) -> dict:
    def extract(diag, state):
        raw = diag["parameter_gradients_raw"]
        weighted = diag["parameter_gradients_weighted"]
        mask_p = diag["mask_gradients"]["P"]
        reg_norm = mask_p["reg"]["norm"]
        term_norms = {term: mask_p[term]["norm"] for term in TERMS if term in mask_p}
        total = sum(term_norms.values())
        return {
            "state": state,
            "A_loss_on_A_channel": raw["A"]["final_weight_A_norm"],
            "P_loss_on_P_channel": raw["P"]["final_weight_P_norm"],
            "detection_ratio_P_over_A": diag["detection_final_channel_norm_ratio_P_over_A"],
            "A_loss_trunk_share": weighted.get("A", {}).get("relative_contribution"),
            "P_loss_trunk_share": weighted.get("P", {}).get("relative_contribution"),
            "reg_maskP_norm_share": (reg_norm / total) if total else None,
            "reg_maskP_norm": reg_norm,
            "cosine_maskP_reg_vs_detection": diag["cosine_mask_P_weighted"].get(
                "detection_vs_reg"),
            "cosine_maskP_reg_vs_P": diag["cosine_mask_P_weighted"].get("P_vs_reg"),
            "cosine_maskP_reg_vs_A": diag["cosine_mask_P_weighted"].get("A_vs_reg"),
            "sign_conflict_maskP_reg_vs_A": diag["sign_conflict_mask_P"].get("A_vs_reg"),
            "sign_conflict_maskP_reg_vs_P": diag["sign_conflict_mask_P"].get("P_vs_reg"),
            "trunk_cosine_A_vs_P": diag["cosine_trunk_weighted"].get("A_vs_P"),
            "mask_P_A_grad_norm": mask_p["A"]["norm"],
            "mask_P_P_grad_norm": mask_p["P"]["norm"],
            "mask_P_std": diag["train_mask_stats"]["P"]["std"],
            "mask_A_mean": diag["train_mask_stats"]["A"]["mean"],
            "mask_P_mean": diag["train_mask_stats"]["P"]["mean"],
        }
    return {"init": extract(init, "init"), "final": extract(final, "final")}


def scan_headline(scan: dict) -> dict:
    clean = [entry for entry in scan["summary"] if entry["condition"] == "clean"]
    snr = np.array([entry["snr_db_mean"] if entry["snr_db_mean"] is not None else np.nan
                    for entry in clean])
    a_pres = np.array([entry["A_presence_mean"] for entry in clean])
    p_pub = np.array([entry["P_public_mean"] for entry in clean])
    mask = np.isfinite(snr)
    parallel = scan["parallel_reference"]
    bounds = scan["feasibility_bounds"]
    detection_ok = [entry for entry in clean
                    if entry["A_presence_mean"] >= bounds["A_presence_min"]
                    and entry["P_public_mean"] >= bounds["P_public_min"]
                    and entry["A_bit_acc_mean"] >= bounds["A_bit_acc_min"]
                    and entry["snr_db_mean"] is not None]
    best_snr = max(detection_ok, key=lambda entry: entry["snr_db_mean"]) if detection_ok else None
    return {
        "n_grid_points": len(clean),
        "n_clips_per_cell": scan["records"][0]["n"] if scan["records"] else None,
        "summary_n_field_note": (
            "scan summary rows aggregate all fixed training clips; the summary.n "
            "field counts aggregated rows, while each row aggregates n_clips_per_cell clips"
        ),
        "n_feasible": len(scan["feasible_points"]),
        "selected_point": scan["selected_point"],
        "selected_reason": scan["selected_reason"],
        "parallel_reference": parallel,
        "feasibility_bounds": bounds,
        "pearson_snr_vs_A_presence": float(np.corrcoef(snr[mask], a_pres[mask])[0, 1])
        if mask.sum() > 2 else None,
        "pearson_snr_vs_P_public": float(np.corrcoef(snr[mask], p_pub[mask])[0, 1])
        if mask.sum() > 2 else None,
        "max_snr_point_with_detection_bounds": best_snr,
        "snr_gain_of_best_detection_ok_over_parallel": (
            None if best_snr is None
            else best_snr["snr_db_mean"] - parallel["snr_db_mean"]
        ),
    }


def variant_headline(name: str, summary: dict, screening: dict,
                     diagnostics: dict | None) -> dict:
    if not summary:
        return {"skipped": True}
    clean = summary.get("clean", {})
    final = clean.get("Learned_final", {})
    init = clean.get("Learned_init", {})
    margins = summary.get("margins_vs_parallel", {})
    grad_final = diagnostics.get("parameter_gradients_raw", {}) if diagnostics else {}
    return {
        "origin": summary.get("origin"),
        "clean_Learned_final": {
            metric: final.get(metric, {}).get("mean") for metric in
            ("A_presence", "A_bit_acc", "P_confidence_public", "snr_db", "pesq_wb", "stoi")
        },
        "clean_Learned_init": {
            metric: init.get(metric, {}).get("mean") for metric in
            ("A_presence", "A_bit_acc", "P_confidence_public", "snr_db", "pesq_wb", "stoi")
        },
        "GN20_Learned_final": {
            metric: summary.get("GN20", {}).get("Learned_final", {}).get(metric, {}).get("mean")
            for metric in ("A_presence", "A_bit_acc", "P_confidence_public")
        },
        "margins": {
            metric: {
                "mean_delta": entry.get("mean_delta"),
                "lower95": entry.get("speaker_cluster_bootstrap95", [None, None])[0],
                "required": entry.get("required_lower_bound"),
                "passed": entry.get("passed"),
            }
            for metric, entry in margins.items()
        },
        "mask_degeneration_validation": summary.get("final_mask_degeneration_validation"),
        "mask_degeneration_train": summary.get("final_mask_degeneration_train"),
        "screening": screening,
        "diagnostics_final_detection_ratio_P_over_A":
            summary.get("diagnostics_final_summary", {}).get(
                "detection_final_channel_norm_ratio_P_over_A"),
        "A_loss_final_weight_A_norm": grad_final.get("A", {}).get("final_weight_A_norm"),
        "P_loss_final_weight_P_norm": grad_final.get("P", {}).get("final_weight_P_norm"),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rundir", default="evidence/bench/masknet_phase1b")
    parser.add_argument("--figdir", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-checksums", action="store_true")
    args = parser.parse_args()
    rundir = REPO / args.rundir
    figdir = Path(args.figdir) if args.figdir else rundir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    meta = load_json(rundir / "run_meta.json")
    scan = load_json(rundir / "scan.json")
    screening = load_json(rundir / "screening.json")
    baseline = load_json(rundir / "baselines/eval_summary.json")
    split_review = load_json(rundir / "split_review.json")
    stage11_init = load_json(rundir / "stage11_diagnostics/init.json")
    stage11_final = load_json(rundir / "stage11_diagnostics/final.json")

    variant_names = [entry["name"] for entry in load_json(
        rundir / "config_resolved.json")["variants"]]
    logs = {}
    summaries = {}
    variants_screening = {}
    diagnostics = {}
    for name in variant_names:
        variant_dir = rundir / "variants" / name
        logs[name] = load_log(variant_dir / "train_log.csv")
        summary_path = variant_dir / "eval_summary.json"
        summaries[name] = load_json(summary_path) if summary_path.exists() else None
        screening_path = variant_dir / "screening.json"
        variants_screening[name] = load_json(screening_path) if screening_path.exists() else {}
        final_path = variant_dir / "diagnostics_final.json"
        diagnostics[name] = load_json(final_path) if final_path.exists() else None

    figures = [
        figure_stage11_gradients(stage11_init, stage11_final, figdir),
        figure_channel_ratio(stage11_init, stage11_final, figdir),
        figure_scan_tradeoff(scan, figdir),
        figure_scan_heatmaps(scan, figdir),
        figure_variant_curves(logs, figdir),
        figure_variant_gradients(logs, figdir),
        figure_variant_masks(summaries, figdir),
        figure_validation_comparison(
            baseline["clean"], summaries, scan["selected_point"], figdir,
        ),
        figure_screening(screening, figdir),
        figure_margins(summaries, figdir),
    ]
    figures = [path for path in figures if path is not None]

    analysis = {
        "schema": "a045.masknet_ap.phase1b.analysis.v1",
        "generated_at": utc_now(),
        "run": {
            "status": meta["status"],
            "decision": meta["decision"],
            "smoke": meta.get("smoke", False),
            "total_elapsed_sec": meta["total_elapsed_sec"],
            "budget_sec": meta["budget_sec"],
            "wall_clock_under_budget": meta["wall_clock_under_budget"],
            "peak_rss_mb": meta["peak_rss_mb"],
            "frozen_unchanged": meta["frozen_unchanged"],
            "archive_verified": meta["archive_verification"]["passed"],
            "any_pass": meta["any_pass"],
        },
        "identity": meta["identity"],
        "stage11_gradient_diagnostics": h1_h2_diagnostics(stage11_init, stage11_final),
        "scan": scan_headline(scan),
        "variants": {
            name: variant_headline(name, summaries[name], variants_screening[name],
                                   diagnostics[name])
            for name in variant_names
        },
        "training": {
            name: training_headline(logs[name]) for name in variant_names
        },
        "h3_control_300": h3_diagnostics(logs.get("control_300", [])),
        "baseline_clean": baseline["clean"],
        "baseline_GN20": baseline["GN20"],
        "screening": screening,
        "split_review": {
            key: split_review[key] for key in
            ("counts", "train_total_audio_hours", "phase1b_training_clips",
             "four_way_disjoint", "calibration_reused_for_training_or_validation",
             "test_audio_loaded", "paper_scale_reference", "conclusion")
        },
        "caveats": [
            "Single-batch pilot on 4 training clips; not a generalisation result.",
            "Validation has 4 speakers / 40 clips; speaker-cluster intervals are coarse.",
            "All scores are raw; no threshold, TPR or FPR is computed.",
            "The neural router is an independent reimplementation with 11,090 parameters, "
            "not the authors' MaskNet.",
            "min_floor is an independent improvement variant, not a paper formula.",
        ],
    }
    out_path = Path(args.out) if args.out else rundir / "analysis_metrics.json"
    out_path.write_text(json.dumps(analysis, indent=2, ensure_ascii=False) + "\n")

    def display_path(path: Path) -> str:
        try:
            return str(path.relative_to(REPO))
        except ValueError:
            return str(path)

    manifest = {
        "schema": "a045.masknet_ap.phase1b.figures.v1",
        "generated_at": utc_now(),
        "source_run": display_path(rundir),
        "figures": [
            {"path": display_path(path), "sha256": sha256_file(path)}
            for path in figures
        ],
    }
    (rundir / "figures.json").write_text(json.dumps(manifest, indent=2) + "\n")

    if not args.no_checksums:
        checksum_path = rundir / "checksums.sha256"
        entries = []
        for path in sorted(rundir.rglob("*")):
            if not path.is_file() or path.resolve() == checksum_path.resolve():
                continue
            entries.append(f"{sha256_file(path)}  {path.relative_to(rundir)}")
        checksum_path.write_text("\n".join(entries) + "\n")

    print(json.dumps({
        "status": analysis["run"]["status"],
        "decision": analysis["run"]["decision"],
        "any_pass": analysis["run"]["any_pass"],
        "scan_feasible": analysis["scan"]["n_feasible"],
        "scan_selected": analysis["scan"]["selected_point"],
        "h2_init_ratio_P_over_A": analysis["stage11_gradient_diagnostics"]["init"][
            "detection_ratio_P_over_A"],
        "h2_final_ratio_P_over_A": analysis["stage11_gradient_diagnostics"]["final"][
            "detection_ratio_P_over_A"],
        "h3_p_grad_mid_over_start": analysis["h3_control_300"]["P_grad_mid_over_start"],
        "variants": {
            name: {
                "passed": screening["variants"].get(name, {}).get("passed"),
                "failed": screening["variants"].get(name, {}).get("failed_checks"),
            }
            for name in variant_names
        },
        "figures": [path.name for path in figures],
    }, indent=2))


if __name__ == "__main__":
    main()