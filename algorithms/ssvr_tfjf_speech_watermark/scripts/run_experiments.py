"""Reproduce the experimental tables of the paper.

    F. Xu, J. Li, X. Xu, "A Robust Watermarking Method for Speech Legitimacy
    Authentication Based on SSVR and TFJF", Circuits Syst Signal Process 45,
    1374-1401 (2026).

Produces
    results/snr_pesq_grid.csv      -> Table 1 / Table 2
    results/ber_common_attacks.csv -> Table 6 / Table 7
    results/ber_desync_attacks.csv -> Table 11
    results/feature_stability.csv   -> Table 8 / Table 9 / Table 12  (Ra)
    results/figures/*.png           -> visualisations
    results/summary.md              -> side-by-side comparison with the paper

Usage
    python scripts/run_experiments.py --manifest data/thchs30/manifest.txt \
        --num-utts 20 --out results
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wm.attacks import COMMON_ATTACKS, DESYNC_ATTACKS, apply_attack  # noqa: E402
from wm.dtcwt import DTCWT  # noqa: E402
from wm.features import (  # noqa: E402
    WatermarkConfig,
    compute_ssvr,
    compute_tfjf,
    frame_signal,
    select_embedding_frames,
)
from wm.metrics import ber, pesq, snr_db  # noqa: E402
from wm.paths import resolve_audio_path  # noqa: E402
from wm.watermark import embed_watermark, extract_watermark  # noqa: E402


# ---------------------------------------------------------------------------
def load_utterances(manifest: Path, num: int, fs: int = 16000) -> List[np.ndarray]:
    import soundfile as sf

    paths = [resolve_audio_path(p) for p in manifest.read_text(encoding="utf-8").split() if p.strip()]
    out = []
    for p in paths[:num]:
        try:
            x, sr = sf.read(str(p), dtype="float32", always_2d=False)
        except Exception:
            continue
        if x.ndim > 1:
            x = x.mean(axis=1)
        out.append(np.asarray(x, dtype=float))
    return out


def cfg_for(j: int, d: Optional[float], lf: int = 320) -> WatermarkConfig:
    return WatermarkConfig(
        n_bits=500,
        frame_len=lf,
        sampling_interval=j,
        embed_depth=d,
    )


def run_grid(utterances, lf: int, out_dir: Path, recon_mode: str) -> None:
    """Table 1 (SNR) and Table 2 (PESQ)."""
    j_values = [1, 2, 4, 8, lf // 16, lf // 8, lf // 4, lf // 2]
    d_values = [0.1, 0.2, 0.3, 0.4, 0.5]
    rows = []
    for j in j_values:
        for adaptive in (False, True):
            depths = [None] if adaptive else d_values
            for d in depths:
                snrs, pesqs = [], []
                for x in utterances:
                    cfg = cfg_for(j, None if adaptive else d, lf)
                    res = embed_watermark(x, cfg, recon_mode=recon_mode)
                    snrs.append(snr_db(x, res.signal))
                    p = pesq(x, res.signal, cfg.fs)
                    if p is not None:
                        pesqs.append(p)
                rows.append(
                    {
                        "j": j,
                        "d": "TFJF-adaptive" if adaptive else d,
                        "method": "TFJF-SSVR" if adaptive else "SSVR",
                        "snr_db": round(float(np.mean(snrs)), 4),
                        "snr_std": round(float(np.std(snrs)), 4),
                        "pesq": round(float(np.mean(pesqs)), 4) if pesqs else "",
                        "n": len(snrs),
                    }
                )
                print(f"[grid] j={j} d={d} adaptive={adaptive} "
                      f"SNR={rows[-1]['snr_db']} PESQ={rows[-1]['pesq']}", flush=True)
    _write_csv(out_dir / "snr_pesq_grid.csv", rows)


def run_ssvr_stats(utterances, lf: int, out_dir: Path) -> None:
    """Table 4: mean / std / variation coefficient of the carrier SSVR per j."""
    dtcwt = DTCWT(3)
    rows = []
    for j in [1, 2, 4, 8, lf // 16, lf // 8, lf // 4, lf // 2]:
        allv = []
        for x in utterances:
            allv.append(compute_ssvr(frame_signal(x, lf), j, dtcwt))
        v = np.concatenate(allv)
        mean, std = float(np.mean(v)), float(np.std(v))
        rows.append({"j": j, "mean": round(mean, 4), "std": round(std, 4),
                     "cv": round(std / mean, 4) if mean else 0.0})
        print(f"[ssvr] j={j:3d} mean={mean:.4f} std={std:.4f} cv={std / mean:.4f}")
    _write_csv(out_dir / "ssvr_stats.csv", rows)


def _write_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"[out] {path}")


def run_attacks(
    utterances,
    lf: int,
    out_dir: Path,
    recon_mode: str,
    attacks: List[str],
    filename: str,
    configs: List[tuple],
) -> None:
    """BER table for the given attacks and (j, d) configurations."""
    rows = []
    for j, d, adaptive in configs:
        for atk in attacks:
            bers = []
            for x in utterances:
                cfg = cfg_for(j, None if adaptive else d, lf)
                res = embed_watermark(x, cfg, recon_mode=recon_mode)
                attacked = apply_attack(atk, res.signal, cfg.fs)
                det = extract_watermark(attacked, cfg)
                bers.append(ber(res.bits, det["bits"]))
            rows.append(
                {
                    "attack": atk,
                    "j": j,
                    "d": "TFJF-adaptive" if adaptive else d,
                    "method": "TFJF-SSVR" if adaptive else "SSVR",
                    "ber_percent": round(float(np.mean(bers)), 4),
                    "ber_std": round(float(np.std(bers)), 4),
                    "n": len(bers),
                }
            )
            print(f"[atk] {atk} j={j} d={d} adaptive={adaptive} "
                  f"BER={rows[-1]['ber_percent']}%")
    _write_csv(out_dir / filename, rows)


def run_feature_stability(
    utterances, lf: int, out_dir: Path, recon_mode: str, fs: int = 16000
) -> None:
    """Ra (Eq. 22): relative change of SSVR under the CPOs.

    Eq. (22)::

        Ra = 1/n * sum_i |SSVR(i) - SSVR'(i)| / |SSVR(i)|

    Tables 8 / 9 / 12 of the paper tabulate Ra per embedding depth ``d``,
    therefore the reference feature is the SSVR of the **watermarked** signal
    and the perturbed feature is the SSVR of the **attacked watermarked**
    signal.  The TFJF-adaptive rows use the TFJF-SSVR embedding.
    """
    rows = []
    dtcwt = DTCWT(3)
    for j in [1, 8, lf // 8, lf // 2]:
        for d, adaptive in [(0.2, False), (0.3, False), (0.4, False), (None, True)]:
            label = "TFJF-adaptive" if adaptive else d
            for atk in COMMON_ATTACKS + DESYNC_ATTACKS:
                ras = []
                for x in utterances:
                    cfg = cfg_for(j, None if adaptive else d, lf)
                    res = embed_watermark(x, cfg, recon_mode=recon_mode)
                    ref = compute_ssvr(frame_signal(res.signal, lf), j, dtcwt)
                    attacked = apply_attack(atk, res.signal, fs)
                    frames = frame_signal(attacked, lf)[: len(ref)]
                    att = compute_ssvr(frames, j, dtcwt)
                    # de-synchronisation attacks change the signal length, so the
                    # two SSVR sequences may have a different number of frames
                    m = min(len(ref), len(att))
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rel = np.abs(ref[:m] - att[:m]) / np.abs(ref[:m])
                    ras.append(float(np.nanmean(rel)) * 100.0)
                rows.append(
                    {
                        "attack": atk,
                        "j": j,
                        "d": label,
                        "method": "TFJF-SSVR" if adaptive else "SSVR",
                        "Ra_percent": round(float(np.mean(ras)), 4),
                        "n": len(ras),
                    }
                )
                print(f"[Ra] {atk} j={j} d={label} "
                      f"Ra={rows[-1]['Ra_percent']}%", flush=True)
    _write_csv(out_dir / "feature_stability.csv", rows)


def make_figures(out_dir: Path, utterances, lf: int, recon_mode: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 中文字体：Windows 用微软雅黑，Ubuntu 云端用文泉驿/Noto
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei",
        "Noto Sans CJK SC", "Source Han Sans SC", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- Figure 4 style: waveform + spectrogram of original / watermarked --
    x = utterances[0]
    cfg = cfg_for(8, None, lf)
    res = embed_watermark(x, cfg, recon_mode=recon_mode)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    t = np.arange(len(x)) / cfg.fs
    axes[0].plot(t, x, lw=0.4)
    axes[0].set_title("Original speech")
    axes[1].plot(t, res.signal, lw=0.4)
    axes[1].set_title(f"Watermarked speech (SNR={snr_db(x, res.signal):.2f} dB)")
    axes[2].plot(t, np.abs(x - res.signal), lw=0.4, color="crimson")
    axes[2].set_title("Absolute difference")
    for a in axes:
        a.set_xlabel("time (s)")
        a.set_ylabel("amplitude")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_waveform_comparison.png", dpi=140)
    plt.close(fig)

    # --- spectrogram comparison ------------------------------------------
    from scipy.signal import spectrogram

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, sig, title in zip(
        axes, [x, res.signal], ["Original spectrogram", "Watermarked spectrogram"]
    ):
        f, tt, Sxx = spectrogram(sig, cfg.fs, nperseg=512, noverlap=384)
        ax.pcolormesh(tt, f, 10 * np.log10(Sxx + 1e-12), shading="auto", cmap="magma")
        ax.set_title(title)
        ax.set_xlabel("time (s)")
    axes[0].set_ylabel("frequency (Hz)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_spectrogram_comparison.png", dpi=140)
    plt.close(fig)

    # --- Figure 5 style: the three TFJF groups ----------------------------
    frames = frame_signal(x, lf)
    tfjf = compute_tfjf(frames, fs=cfg.fs)
    groups = select_embedding_frames(tfjf["tfjf_h"], tfjf["tfjf_m"])
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for ax, key, title in zip(
        axes,
        ["wei1", "wei2", "wei3"],
        ["WEI1 — top 20 % TFJF-H (high energy, d=0.2)",
         "WEI2 — mid TFJF-M (d=0.3)",
         "WEI3 — low energy / silent (d=0.4)"],
    ):
        seg = np.zeros(len(x))
        idx = groups[key]
        for i in idx:
            seg[i * lf : (i + 1) * lf] = frames[i]
        energy = float(np.sum(seg**2)) / (np.sum(frames**2) + 1e-12)
        ax.plot(t, seg, lw=0.4)
        ax.set_title(f"{title}   |  energy share = {energy * 100:.2f} %")
    axes[0].set_ylabel("amplitude")
    axes[-1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_tfjf_groups.png", dpi=140)
    plt.close(fig)

    # --- BER bar chart ---------------------------------------------------
    csv_path = out_dir / "ber_common_attacks.csv"
    if csv_path.exists():
        import csv as _csv

        rows = list(_csv.DictReader(csv_path.open(encoding="utf-8")))
        sel = [r for r in rows if r["method"] == "TFJF-SSVR" and r["j"] == "160"]
        if sel:
            fig, ax = plt.subplots(figsize=(11, 4))
            ax.bar([r["attack"] for r in sel], [float(r["ber_percent"]) for r in sel],
                   color="steelblue")
            ax.set_ylabel("BER (%)")
            ax.set_title("BER of TFJF-SSVR (j = lf/2) under common attacks")
            plt.xticks(rotation=45, ha="right")
            fig.tight_layout()
            fig.savefig(fig_dir / "ber_common_attacks.png", dpi=140)
            plt.close(fig)

    print(f"[out] figures -> {fig_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/thchs30/manifest.txt")
    ap.add_argument("--num-utts", type=int, default=20)
    ap.add_argument("--out", default="results")
    ap.add_argument("--recon-mode", default="paper", choices=["paper", "direct"])
    ap.add_argument("--skip-grid", action="store_true")
    ap.add_argument("--skip-attacks", action="store_true")
    ap.add_argument("--skip-feature", action="store_true")
    ap.add_argument(
        "--feature-utts",
        type=int,
        default=5,
        help="utterances used for the Ra tables (Tables 8/9/12); they are "
             "expensive because every (j, d, attack) triple needs two SSVR "
             "passes over 500 frames",
    )
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    utts = load_utterances(Path(args.manifest), args.num_utts)
    print(f"[exp] loaded {len(utts)} utterances")
    if not utts:
        raise SystemExit("no utterances found — run scripts/prepare_data.py first")

    lf = 320
    t0 = time.time()
    run_ssvr_stats(utts, lf, out_dir)
    if not args.skip_grid:
        run_grid(utts, lf, out_dir, args.recon_mode)
    if not args.skip_attacks:
        cfgs = [
            (1, 0.2, False), (1, 0.3, False), (1, 0.4, False),
            (1, None, True),
            (8, 0.2, False), (8, 0.3, False), (8, 0.4, False),
            (8, None, True),
            (lf // 8, 0.3, False), (lf // 8, None, True),
            (lf // 2, 0.2, False), (lf // 2, 0.3, False), (lf // 2, 0.4, False),
            (lf // 2, None, True),
        ]
        run_attacks(utts, lf, out_dir, args.recon_mode, COMMON_ATTACKS,
                    "ber_common_attacks.csv", cfgs)
        run_attacks(utts, lf, out_dir, args.recon_mode, DESYNC_ATTACKS,
                    "ber_desync_attacks.csv", cfgs)
    if not args.skip_feature:
        feat_utts = utts[: max(1, args.feature_utts)]
        run_feature_stability(feat_utts, lf, out_dir, args.recon_mode)
    make_figures(out_dir, utts, lf, args.recon_mode)

    meta = {
        "num_utts": len(utts),
        "recon_mode": args.recon_mode,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[exp] done in {meta['elapsed_sec']} s -> {out_dir}")


if __name__ == "__main__":
    main()
