#!/usr/bin/env python3
"""Render docs/audioshield/figures/asr_privacy_nisqa.png from docs/audioshield/result_audit.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "docs/audioshield/result_audit.json").read_text(encoding="utf-8"))
OUT = ROOT / "docs/audioshield/figures/asr_privacy_nisqa.png"

orig = DATA["full_retrain"]["original"]
official = DATA["official_pretrained"]["adversarial"]
retrained = DATA["full_retrain"]["adversarial"]

conditions = [
    f"Original\n({orig['asr']['eligible_count']:,}/2,000 valid)",
    f"Official pretrained\n({official['asr']['eligible_count']:,}/2,000 valid)",
    f"Retrained 480k\n({retrained['asr']['eligible_count']:,}/2,000 valid)",
]
labels = ["PSR (%)", "Mean CER (%)", "Mean WER (%)"]
values = {
    "PSR (%)": [orig["asr"]["psr_percent"], official["asr"]["psr_percent"], retrained["asr"]["psr_percent"]],
    "Mean CER (%)": [orig["asr"]["mean_cer_percent"], official["asr"]["mean_cer_percent"], retrained["asr"]["mean_cer_percent"]],
    "Mean WER (%)": [orig["asr"]["mean_wer_percent"], official["asr"]["mean_wer_percent"], retrained["asr"]["mean_wer_percent"]],
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.6), gridspec_kw={"width_ratios": [1.55, 1.0]})
fig.patch.set_facecolor("white")

x = np.arange(len(conditions))
width = 0.26
colors = ["#4c72b0", "#dd8452", "#55a868"]
for i, label in enumerate(labels):
    bars = ax1.bar(x + (i - 1) * width, values[label], width, label=label, color=colors[i], edgecolor="#222222", linewidth=0.5)
    for bar, val in zip(bars, values[label]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, f"{val:.2f}",
                 ha="center", va="bottom", fontsize=8.2)
ax1.axhline(100, color="#888888", linewidth=0.8, linestyle="--")
ax1.text(-0.46, 101.5, "WER = 100%", ha="left", va="bottom", fontsize=7.5, color="#666666")
ax1.set_xticks(x)
ax1.set_xticklabels(conditions, fontsize=8.8)
ax1.set_ylabel("Percent", fontsize=10)
ax1.set_ylim(0, 150)
ax1.set_title("ASR under adversarial perturbation (Whisper-large-v3)", fontsize=11, loc="left")
ax1.grid(axis="y", alpha=0.25)
ax1.legend(fontsize=8.2, loc="upper left", frameon=False)
ax1.text(0.0, -0.27, "Valid clips differ per condition; WER includes insertions and can exceed 100%.\n"
         "Retrained adversarial excludes 1,204 anomalies (1,202 empty, 2 repeated transcripts).",
         transform=ax1.transAxes, fontsize=7.8, color="#444444", va="top")

nisqa = [orig["nisqa"], official["nisqa"], retrained["nisqa"]]
means = [n["mean"] for n in nisqa]
lo = [n["mean"] - n["ci95_low"] for n in nisqa]
hi = [n["ci95_high"] - n["mean"] for n in nisqa]
bars = ax2.bar(x, means, 0.55, color=["#4c72b0", "#dd8452", "#55a868"], edgecolor="#222222", linewidth=0.5)
ax2.errorbar(x, means, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=1.2, capsize=4)
for bar, m, n in zip(bars, means, nisqa):
    ax2.text(bar.get_x() + bar.get_width() / 2, n["ci95_high"] + 0.08,
             f"{m:.2f}\n[{n['ci95_low']:.2f}, {n['ci95_high']:.2f}]",
             ha="center", va="bottom", fontsize=8.0)
ax2.set_xticks(x)
ax2.set_xticklabels(["Original", "Official\npretrained", "Retrained\n480k"], fontsize=8.8)
ax2.set_ylabel("NISQA MOS (mean, 95% CI)", fontsize=10)
ax2.set_ylim(0, 5.0)
ax2.set_title("Speech quality (NISQA, all 2,000 clips)", fontsize=11, loc="left")
ax2.grid(axis="y", alpha=0.25)

fig.suptitle("AudioShield - offline VCTK 2,000-clip evaluation (teammate offline run, 2026-12-05)\n"
             "source: docs/audioshield/result_audit.json; not re-run during the 2026-12-22 ECS deployment check",
             fontsize=10.5, x=0.5, y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.93))
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=150, metadata={"Software": "matplotlib"})
print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
