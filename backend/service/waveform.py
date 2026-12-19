"""Waveform plot shared by the upload API and report generation."""

from pathlib import Path


def save_waveform_compare_png(orig, marked, sr: int, out_path: Path, *, dpi: int = 140) -> None:
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    orig_ch = np.asarray(orig, dtype=np.float64)
    marked_ch = np.asarray(marked, dtype=np.float64)
    if orig_ch.ndim == 2:
        orig_ch = orig_ch[:, 0]
    if marked_ch.ndim == 2:
        marked_ch = marked_ch[:, 0]

    n = min(len(orig_ch), len(marked_ch))
    orig_ch, marked_ch = orig_ch[:n], marked_ch[:n]
    diff = marked_ch - orig_ch

    step = max(1, n // 4000)
    t = np.arange(0, n, step) / float(sr)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 4.8), sharex=True, dpi=dpi)
    ax1.plot(t, orig_ch[::step], label="Original (L)", color="#64748b", linewidth=0.8, alpha=0.85)
    ax1.plot(t, marked_ch[::step], label="Watermarked (L)", color="#2563eb", linewidth=0.7, alpha=0.75)
    ax1.set_title("Waveform Comparison: Original vs Watermarked")
    ax1.set_ylabel("Amplitude")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.plot(t, diff[::step], label="Residual (Marked - Original)", color="#dc2626", linewidth=0.7)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Difference")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
