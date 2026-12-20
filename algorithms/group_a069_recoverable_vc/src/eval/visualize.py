"""
Visualization utilities for Recoverable Audio Adversarial Examples:
1. Mel-spectrogram & perturbation heatmaps (Clean x, Protected x+delta, Recovered x+delta-delta', delta, residual)
2. Attack & recovery optimization convergence curves
3. t-SNE speaker embedding distribution plot (reproducing paper Fig. 3)
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE


plt.rcParams["axes.unicode_minus"] = False


def plot_mel_and_perturbation(
    clean_mel: np.ndarray,
    adv_mel: np.ndarray,
    rec_mel: np.ndarray,
    out_path: str,
    title_prefix: str = "",
) -> str:
    """Plot 2x3 grid: Clean, Protected, Recovered, Attack delta, Residual (adv-rec vs clean), Energy Diff."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    # Expect [C, T]
    if clean_mel.ndim == 3:
        clean_mel = clean_mel[0]
    if adv_mel.ndim == 3:
        adv_mel = adv_mel[0]
    if rec_mel.ndim == 3:
        rec_mel = rec_mel[0]

    t = min(clean_mel.shape[1], adv_mel.shape[1], rec_mel.shape[1])
    clean_mel = clean_mel[:, :t]
    adv_mel = adv_mel[:, :t]
    rec_mel = rec_mel[:, :t]

    delta_atk = adv_mel - clean_mel
    delta_rec = adv_mel - rec_mel
    residual = rec_mel - clean_mel

    fig, axes = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)

    vmin, vmax = np.percentile(clean_mel, 2), np.percentile(clean_mel, 98)
    im0 = axes[0, 0].imshow(clean_mel, aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
    axes[0, 0].set_title(f"{title_prefix}Clean Mel (x)")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].imshow(adv_mel, aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
    axes[0, 1].set_title("Protected Mel (x + delta)")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    im2 = axes[0, 2].imshow(rec_mel, aspect="auto", origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
    axes[0, 2].set_title("Recovered Mel (x + delta - delta')")
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    dmax = max(float(np.abs(delta_atk).max()), float(np.abs(residual).max()), 1e-3)
    im3 = axes[1, 0].imshow(delta_atk, aspect="auto", origin="lower", cmap="coolwarm", vmin=-dmax, vmax=dmax)
    axes[1, 0].set_title(f"Attack Perturbation delta (L2={np.linalg.norm(delta_atk):.2f})")
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    im4 = axes[1, 1].imshow(delta_rec, aspect="auto", origin="lower", cmap="coolwarm", vmin=-dmax, vmax=dmax)
    axes[1, 1].set_title(f"Recovery Perturbation delta' (L2={np.linalg.norm(delta_rec):.2f})")
    fig.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    im5 = axes[1, 2].imshow(residual, aspect="auto", origin="lower", cmap="coolwarm", vmin=-dmax, vmax=dmax)
    axes[1, 2].set_title(f"Residual delta - delta' (L2={np.linalg.norm(residual):.2f})")
    fig.colorbar(im5, ax=axes[1, 2], fraction=0.046)

    for ax in axes.flat:
        ax.set_xlabel("Frames")
        ax.set_ylabel("Mel Bins")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_optimization_curves(
    atk_loss: List[float],
    atk_sim_orig: List[float],
    atk_sim_tgt: List[float],
    rec_loss: List[float],
    rec_sim_orig: List[float],
    rec_sim_tgt: List[float],
    log_interval: int,
    out_path: str,
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

    x_atk = [i * log_interval for i in range(len(atk_sim_orig))]
    axes[0].plot(x_atk, atk_sim_orig, label="CosSim to Original (x)", linewidth=2, color="#1f77b4")
    axes[0].plot(x_atk, atk_sim_tgt, label="CosSim to Target (y)", linewidth=2, color="#d62728")
    axes[0].set_title("Attack Process: Speaker Embedding Shift")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Cosine Similarity (AdaIN-VC Es)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    x_rec = [i * log_interval for i in range(len(rec_sim_tgt))]
    if rec_sim_orig:
        axes[1].plot(x_rec, rec_sim_orig, label="CosSim to Original (x)", linewidth=2, color="#2ca02c")
    axes[1].plot(x_rec, rec_sim_tgt, label="CosSim to Target (y)", linewidth=2, color="#d62728")
    axes[1].set_title("Recovery Process: Speaker Embedding Restoration")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Cosine Similarity (AdaIN-VC Es)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_tsne_comparison(
    embeddings_by_group: Dict[str, np.ndarray],
    out_path: str,
    title: str = "t-SNE Analysis of Speaker Embeddings",
    seed: int = 42,
) -> str:
    """Plot t-SNE projection of speaker embeddings across groups
    (e.g., Clean x, Protected x+delta, VC(OI), VC(AI), VC(RI), Target y)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    all_embs = []
    labels = []
    for name, arr in embeddings_by_group.items():
        if len(arr) == 0:
            continue
        all_embs.append(arr)
        labels.extend([name] * len(arr))

    X = np.vstack(all_embs)
    perplexity = max(2, min(30, (len(X) - 1) // 3))
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed, init="pca", learning_rate="auto")
    coords = tsne.fit_transform(X)

    fig, ax = plt.subplots(figsize=(7.5, 6), constrained_layout=True)
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    markers = ["o", "^", "s", "X", "D", "P"]

    offset = 0
    for idx, (name, arr) in enumerate(embeddings_by_group.items()):
        n = len(arr)
        if n == 0:
            continue
        pts = coords[offset : offset + n]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            label=name,
            color=palette[idx % len(palette)],
            marker=markers[idx % len(markers)],
            alpha=0.82,
            s=48,
            edgecolors="white",
            linewidths=0.5,
        )
        offset += n

    ax.set_title(title)
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.25)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_tsne_three_panel(
    clean_embs: np.ndarray,
    adv_embs: np.ndarray,
    vc_oi_embs: np.ndarray,
    vc_ai_embs: np.ndarray,
    vc_ri_embs: np.ndarray,
    out_path: str,
    title_prefix: str = "",
    seed: int = 42,
) -> str:
    """Reproduce Paper Fig. 3 style 3-panel t-SNE (Original / Adversarial / Recovery)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    panels = [
        ("Original Input (OI)", vc_oi_embs),
        ("Adversarial Input (AI)", vc_ai_embs),
        ("Recovery Input (RI)", vc_ri_embs),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)

    for ax, (ptitle, vc_arr) in zip(axes, panels):
        X = np.vstack([clean_embs, adv_embs, vc_arr])
        n1, n2, n3 = len(clean_embs), len(adv_embs), len(vc_arr)
        perp = max(2, min(25, (len(X) - 1) // 3))
        coords = TSNE(
            n_components=2, perplexity=perp, random_state=seed, init="pca", learning_rate="auto"
        ).fit_transform(X)
        c_clean = coords[:n1]
        c_adv = coords[n1 : n1 + n2]
        c_vc = coords[n1 + n2 :]

        ax.scatter(c_clean[:, 0], c_clean[:, 1], label="Clean samples (x)", color="#d62728", alpha=0.82, s=42)
        ax.scatter(c_adv[:, 0], c_adv[:, 1], label="Adversarial samples (x+d)", color="#2ca02c", alpha=0.75, s=42)
        ax.scatter(c_vc[:, 0], c_vc[:, 1], label="VC output", color="#1f77b4", marker="^", alpha=0.88, s=52)
        ax.set_title(f"{title_prefix}{ptitle}")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, frameon=True)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_benchmark_bars(summary: dict, out_path: str) -> str:
    """Plot Table I (ASR %) and Table II (PESQ / STOI) comparison bar charts."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    approaches = list(summary["approaches"].keys())
    has_freevc = all("freevc_asr_pct" in summary["approaches"][a] for a in approaches)
    ncols = 3 if has_freevc else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.5), constrained_layout=True)

    x = np.arange(len(approaches))
    w = 0.25

    # Panel 1: White-box AdaIN-VC ASR
    ax = axes[0]
    oi = [summary["approaches"][a]["chou_asr_pct"]["OI"] for a in approaches]
    ai = [summary["approaches"][a]["chou_asr_pct"]["AI"] for a in approaches]
    ri = [summary["approaches"][a]["chou_asr_pct"]["RI"] for a in approaches]
    ax.bar(x - w, oi, w, label="OI (Original)", color="#1f77b4")
    ax.bar(x, ai, w, label="AI (Protected)", color="#d62728")
    ax.bar(x + w, ri, w, label="RI (Recovered)", color="#2ca02c")
    ax.set_title("White-box AdaIN-VC: Clone ASR (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([a.upper() for a in approaches])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Attack Success Rate (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    if has_freevc:
        ax = axes[1]
        foi = [summary["approaches"][a]["freevc_asr_pct"]["OI"] for a in approaches]
        fai = [summary["approaches"][a]["freevc_asr_pct"]["AI"] for a in approaches]
        fri = [summary["approaches"][a]["freevc_asr_pct"]["RI"] for a in approaches]
        ax.bar(x - w, foi, w, label="OI (Original)", color="#1f77b4")
        ax.bar(x, fai, w, label="AI (Protected)", color="#d62728")
        ax.bar(x + w, fri, w, label="RI (Recovered)", color="#2ca02c")
        ax.set_title("Black-box FreeVC: Clone ASR (%)")
        ax.set_xticks(x)
        ax.set_xticklabels([a.upper() for a in approaches])
        ax.set_ylim(0, 108)
        ax.set_ylabel("Attack Success Rate (%)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()

    # Last panel: PESQ (adv vs rec)
    ax = axes[-1]
    pa = [summary["approaches"][a]["quality"]["pesq_adv"] or 0 for a in approaches]
    pr = [summary["approaches"][a]["quality"]["pesq_rec"] or 0 for a in approaches]
    ax.bar(x - w / 1.5, pa, w * 1.2, label="Protected (a)", color="#ff7f0e")
    ax.bar(x + w / 1.5, pr, w * 1.2, label="Recovered (r)", color="#2ca02c")
    ax.set_title("Speech Quality (PESQ, Higher = Better)")
    ax.set_xticks(x)
    ax.set_xticklabels([a.upper() for a in approaches])
    ax.set_ylim(0, 4.5)
    ax.set_ylabel("PESQ")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
