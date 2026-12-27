"""Implementation comparison: faithful pipeline vs. simplified variants.

The project ships the faithful implementation of the paper (DTCWT + SVD
singular values + Eq. (19)).  A simplified version of the same idea was
written earlier by a team-mate.  This script evaluates both — plus the two
intermediate variants that isolate *which* simplification costs what — on the
same THCHS-30 utterances, the same 14 common + 10 de-synchronisation attacks
and the same metrics, so the comparison in the report is quantitative instead
of anecdotal.

Outputs
-------
``results/baseline_compare.csv``          variant x attack BER
``results/baseline_compare_summary.csv``  one row per variant
``results/baseline_compare.json``         full result dictionary
``results/figures/baseline_compare.png``  summary bars + per-attack heat map

    python scripts/run_baseline_compare.py --manifest data/thchs30/manifest.txt \
        --num-utts 8 --out results
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wm.attacks import COMMON_ATTACKS, DESYNC_ATTACKS, apply_attack  # noqa: E402
from wm.baseline_dwt import VARIANTS, embed_variant, extract_variant  # noqa: E402
from wm.features import WatermarkConfig  # noqa: E402
from wm.metrics import ber, snr_db  # noqa: E402
from wm.paths import resolve_audio_path  # noqa: E402


def load_utterances(manifest: Path, num: int) -> List[np.ndarray]:
    import soundfile as sf

    out: List[np.ndarray] = []
    for line in manifest.read_text(encoding="utf-8").split():
        if len(out) >= num:
            break
        try:
            x, _ = sf.read(str(resolve_audio_path(line)), dtype="float32", always_2d=False)
        except Exception:
            continue
        if x.ndim > 1:
            x = x.mean(axis=1)
        out.append(np.asarray(x, dtype=float))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/thchs30/manifest.txt")
    ap.add_argument("--num-utts", type=int, default=8)
    ap.add_argument("--j", type=int, default=8)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    out_dir = Path(args.out)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    utts = load_utterances(Path(args.manifest), args.num_utts)
    if not utts:
        raise SystemExit("no utterances found")
    print(f"[cmp] {len(utts)} utterances, j={args.j}")

    conditions: List[str] = ["NONE"] + list(COMMON_ATTACKS) + list(DESYNC_ATTACKS)
    cfg = WatermarkConfig(n_bits=500, frame_len=320, sampling_interval=args.j,
                          embed_depth=None)

    per_variant: Dict[str, Dict[str, List[float]]] = {}
    snr_by_variant: Dict[str, List[float]] = {}
    meta: Dict[str, Dict] = {}

    t0 = time.time()
    for vname in [v.strip() for v in args.variants.split(",") if v.strip()]:
        if vname not in VARIANTS:
            raise SystemExit(f"unknown variant {vname!r}; known: {sorted(VARIANTS)}")
        variant = VARIANTS[vname]
        tv = time.time()
        per_condition: Dict[str, List[float]] = {c: [] for c in conditions}
        snrs: List[float] = []
        for x in utts:
            res = embed_variant(x, cfg, variant)
            y0 = res["signal"]
            snrs.append(snr_db(x[: len(y0)], y0))
            for cond in conditions:
                y = y0 if cond == "NONE" else apply_attack(cond, y0, cfg.fs)
                det = extract_variant(y, cfg, variant, n_bits=res["n_frames"])
                n = min(len(res["bits"]), len(det["bits"]))
                per_condition[cond].append(ber(res["bits"][:n], det["bits"][:n]))
        per_variant[vname] = per_condition
        snr_by_variant[vname] = snrs
        meta[vname] = {
            "label": variant.label,
            "transform": variant.transform,
            "ssvr_source": variant.ssvr_source,
            "embed": variant.embed,
            "split": variant.split,
            "depth_rule": variant.depth_rule,
            "j": variant.resolved_j(cfg),
        }
        common = float(np.mean([np.mean(per_condition[c]) for c in COMMON_ATTACKS]))
        desync = float(np.mean([np.mean(per_condition[c]) for c in DESYNC_ATTACKS]))
        print(f"[cmp] {vname:12s} j={meta[vname]['j']:3d} SNR={np.mean(snrs):6.2f} dB  "
              f"BER none={np.mean(per_condition['NONE']):5.2f}%  common={common:6.2f}%  "
              f"desync={desync:6.2f}%  ({time.time() - tv:.1f} s)")

    # --- per-attack CSV --------------------------------------------------
    rows: List[Dict] = []
    for vname, per_condition in per_variant.items():
        for cond in conditions:
            vals = per_condition[cond]
            rows.append({
                "variant": vname,
                "label": meta[vname]["label"],
                "condition": cond,
                "ber_mean_percent": round(float(np.mean(vals)), 4),
                "ber_std_percent": round(float(np.std(vals)), 4),
                "n_utts": len(vals),
            })
    with (out_dir / "baseline_compare.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # --- summary ---------------------------------------------------------
    summary: List[Dict] = []
    for vname, per_condition in per_variant.items():
        summary.append({
            "variant": vname,
            "label": meta[vname]["label"],
            "j": meta[vname]["j"],
            "snr_db": round(float(np.mean(snr_by_variant[vname])), 3),
            "ber_none_percent": round(float(np.mean(per_condition["NONE"])), 4),
            "ber_common_mean_percent": round(
                float(np.mean([np.mean(per_condition[c]) for c in COMMON_ATTACKS])), 4),
            "ber_desync_mean_percent": round(
                float(np.mean([np.mean(per_condition[c]) for c in DESYNC_ATTACKS])), 4),
        })
    with (out_dir / "baseline_compare_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    payload = {
        "config": {"num_utts": len(utts), "j": args.j, "n_bits": cfg.n_bits,
                   "frame_len": cfg.frame_len, "fs": cfg.fs},
        "variants": meta,
        "summary": summary,
        "per_attack": {v: {c: float(np.mean(vals)) for c, vals in per.items()}
                       for v, per in per_variant.items()},
    }
    (out_dir / "baseline_compare.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- figure ----------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = [
            "Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei",
            "Noto Sans CJK SC", "Source Han Sans SC", "DejaVu Sans",
        ]
        plt.rcParams["axes.unicode_minus"] = False

        names = list(per_variant.keys())
        labels = [meta[v]["label"] for v in names]
        groups = ["无攻击", "常见攻击均值", "失同步攻击均值"]
        values = np.array([[
            np.mean(per_variant[v]["NONE"]),
            np.mean([np.mean(per_variant[v][c]) for c in COMMON_ATTACKS]),
            np.mean([np.mean(per_variant[v][c]) for c in DESYNC_ATTACKS]),
        ] for v in names])

        fig, axes = plt.subplots(1, 2, figsize=(15, 6),
                                 gridspec_kw={"width_ratios": [1.0, 1.35]})

        ax = axes[0]
        width = 0.8 / len(names)
        xpos = np.arange(len(groups))
        for k, (v, lab) in enumerate(zip(names, labels)):
            ax.bar(xpos + k * width - 0.4 + width / 2, values[k], width, label=lab)
        for k in range(len(names)):
            for i in range(len(groups)):
                ax.text(xpos[i] + k * width - 0.4 + width / 2, values[k][i] + 0.6,
                        f"{values[k][i]:.1f}", ha="center", fontsize=7)
        ax.set_xticks(xpos)
        ax.set_xticklabels(groups)
        ax.set_ylabel("BER (%)")
        ax.set_title("两版实现对比：BER（越低越好）")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

        ax = axes[1]
        order = list(COMMON_ATTACKS) + list(DESYNC_ATTACKS)
        mat = np.array([[np.mean(per_variant[v][c]) for v in names] for c in order])
        im = ax.imshow(mat, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=50)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([meta[v]["label"] for v in names], rotation=20, ha="right", fontsize=8)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order, fontsize=8)
        ax.set_title("逐攻击 BER (%)")
        for i in range(mat.shape[0]):
            for k in range(mat.shape[1]):
                ax.text(k, i, f"{mat[i, k]:.1f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.suptitle("完整实现 vs 简化实现（THCHS-30 %d 条，j=%d）" % (len(utts), args.j))
        fig.tight_layout()
        fig.savefig(out_dir / "figures" / "baseline_compare.png", dpi=140)
        plt.close(fig)
        print(f"[cmp] figure -> {out_dir / 'figures' / 'baseline_compare.png'}")
    except Exception as exc:  # pragma: no cover
        print(f"[cmp] figure skipped ({exc})")

    print(f"[cmp] done in {time.time() - t0:.1f} s -> {out_dir}")


if __name__ == "__main__":
    main()
