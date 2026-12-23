#!/usr/bin/env python3
"""Read-only diagnosis of the PA-TFM high-SNR / near-zero-detection anomaly.

The default PatfmConfig is this project's own choice (the paper discloses no
formula or constants).  This script measures why the default fusion produces a
34 dB residual while both embedded watermarks become nearly undetectable:

  * mask magnitude and branch energy attenuation;
  * A-only / P-only / all-one-mask controls;
  * post-hoc residual rescaling (equivalent to scaling both branches);
  * per-branch amplification (does the codeword survive the mask?);
  * one-factor-at-a-time mask-constant sensitivity.

No threshold, no training, no weight modification.  Tuned configurations are
reported as independent sensitivity results, not as paper reproduction.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import common as C  # noqa: E402
import patfm  # noqa: E402
import run_smoke  # noqa: E402
from audioseal_st.models import audioseal_outputs  # noqa: E402

DEFAULT_IDS = ["test:5694-64029-0028", "test:6241-66616-0010"]
DEFAULT_OUT = REPO / "evidence/bench/diagnostics/patfm.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def rms(t: torch.Tensor) -> float:
    return float(t.square().mean().sqrt())


def corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten()
    b = b.flatten()
    denom = a.square().mean().sqrt() * b.square().mean().sqrt()
    return float((a * b).mean() / denom.clamp_min(1e-30))


def tstats(t: torch.Tensor) -> dict:
    a = t.detach().flatten().float().numpy()
    return {
        "mean": round(float(a.mean()), 6),
        "min": round(float(a.min()), 6),
        "max": round(float(a.max()), 6),
        "p10": round(float(np.percentile(a, 10)), 6),
        "p50": round(float(np.percentile(a, 50)), 6),
        "p90": round(float(np.percentile(a, 90)), 6),
        "frac_gt_0.5": round(float((a > 0.5).mean()), 6),
        "frac_lt_0.01": round(float((a < 0.01).mean()), 6),
    }


@torch.inference_mode()
def score_light(models: C.Models, wave: torch.Tensor) -> dict:
    presence, bits = audioseal_outputs(models.base_det, wave)
    p = np.asarray(models.perth.get_watermark(
        wave.flatten().cpu().numpy(), sample_rate=C.SR, round=False), dtype=np.float64)
    msg = C.message_tensor()
    acc = float(((bits >= 0.5) == msg.bool()).float().mean())
    return {
        "A_presence": round(float(presence.mean()), 6),
        "A_presence_min": round(float(presence.min()), 6),
        "A_bit_acc": round(acc, 6),
        "P_confidence": round(float(p.mean()), 6),
    }


def residual_metrics(x: torch.Tensor, y: torch.Tensor) -> dict:
    d = y - x
    return {
        "snr_db": round(patfm.residual_snr_db(x, y), 4),
        "residual_power": round(float(d.square().mean()), 10),
        "residual_rms": round(rms(d), 8),
        "output_peak": round(float(y.abs().max()), 6),
        "clip_fraction": round(float((y.abs() > 1.0).float().mean()), 6),
    }


def mask_inputs(x: torch.Tensor, cfg: patfm.PatfmConfig):
    window = torch.hann_window(cfg.n_fft, dtype=x.dtype)
    power = patfm._stft(x, cfg, window).abs().square()
    capacity = ((patfm.local_snr_db(power, cfg) - cfg.lsnr_lo_db)
                / (cfg.lsnr_hi_db - cfg.lsnr_lo_db)).clamp(0.0, 1.0)
    gate = patfm.quiet_gate(x, power.shape[-1], cfg)
    cap = capacity * gate
    tonal = (1.0 - patfm.spectral_flatness(power, cfg)).clamp(0.0, 1.0)
    m_a, m_p, diag = patfm.masks(x, cfg, window)
    return {
        "window": window,
        "capacity_raw": capacity,
        "quiet_gate": gate,
        "capacity": cap,
        "tonal": tonal,
        "m_a": m_a,
        "m_p": m_p,
        "diag": diag,
    }


def branch_metrics(x: torch.Tensor, da: torch.Tensor, dp: torch.Tensor,
                   masks_in: dict, cfg: patfm.PatfmConfig) -> dict:
    window = masks_in["window"]
    m_a, m_p = masks_in["m_a"], masks_in["m_p"]
    d_a = patfm._stft(da, cfg, window)
    d_p = patfm._stft(dp, cfg, window)
    n = x.shape[-1]
    y_a = torch.istft(m_a * d_a, cfg.n_fft, cfg.hop, window=window,
                      length=n).unsqueeze(1)
    y_p = torch.istft(m_p * d_p, cfg.n_fft, cfg.hop, window=window,
                      length=n).unsqueeze(1)
    combo = y_a + y_p
    p_a = float((m_a * d_a).abs().square().mean())
    p_p = float((m_p * d_p).abs().square().mean())
    p_a_raw = float(d_a.abs().square().mean())
    p_p_raw = float(d_p.abs().square().mean())
    return {
        "branch_A_residual_rms": round(rms(y_a), 8),
        "branch_P_residual_rms": round(rms(y_p), 8),
        "sum_branch_residual_rms": round(rms(combo), 8),
        "branch_A_power_ratio_stft": round(p_a / max(p_a_raw, 1e-30), 8),
        "branch_P_power_ratio_stft": round(p_p / max(p_p_raw, 1e-30), 8),
        "cancellation_ratio": round(
            rms(combo) / max(math.sqrt(rms(y_a) ** 2 + rms(y_p) ** 2), 1e-30), 6),
        "corr_sum_with_A": round(corr(combo, y_a), 6),
        "corr_sum_with_P": round(corr(combo, y_p), 6),
        "corr_A_with_P": round(corr(y_a, y_p), 6),
    }


def manual_fuse(x: torch.Tensor, da: torch.Tensor, dp: torch.Tensor,
                masks_in: dict, cfg: patfm.PatfmConfig,
                use_a: bool = True, use_p: bool = True) -> torch.Tensor:
    window = masks_in["window"]
    d_a = patfm._stft(da, cfg, window)
    d_p = patfm._stft(dp, cfg, window)
    spec = patfm._stft(x, cfg, window)
    if use_a:
        spec = spec + masks_in["m_a"] * d_a
    if use_p:
        spec = spec + masks_in["m_p"] * d_p
    return torch.istft(spec, cfg.n_fft, cfg.hop, window=window,
                       length=x.shape[-1]).unsqueeze(1)


def evaluate(models: C.Models, x: torch.Tensor, wave: torch.Tensor) -> dict:
    wave = wave.clamp(-1, 1)
    return {**residual_metrics(x, wave), **score_light(models, wave)}


def run_clip(models: C.Models, sample: dict) -> dict:
    x = C.load_wave(Path(sample["wav_path"]))
    residuals = C.make_residuals(models, x)
    db, da, dp = residuals["A"], residuals["A_T"], residuals["P"]
    cfg = patfm.PatfmConfig()
    masks_in = mask_inputs(x, cfg)
    diag = masks_in["diag"]

    base_variants = {
        "clean": x,
        "A": (x + db).clamp(-1, 1),
        "P": (x + dp).clamp(-1, 1),
        "Parallel_A_P": (x + db + dp).clamp(-1, 1),
    }
    y_default, _, fuse_diag = patfm.fuse(x, db, dp, cfg)
    base_variants["PA_TFM_default"] = y_default
    base_variants["PA_TFM_A_branch_only"] = manual_fuse(x, db, dp, masks_in, cfg, True, False)
    base_variants["PA_TFM_P_branch_only"] = manual_fuse(x, db, dp, masks_in, cfg, False, True)
    base_variants["PA_TFM_all_one_mask"] = manual_fuse(x, db, dp, {
        **masks_in,
        "m_a": torch.ones_like(masks_in["m_a"]),
        "m_p": torch.ones_like(masks_in["m_p"]),
    }, cfg, True, True)

    baselines = {name: evaluate(models, x, wave) for name, wave in base_variants.items()}

    # Post-hoc residual scaling. Masks depend only on x, so scaling both
    # residuals before fusion is exactly equivalent to scaling the fused
    # residual afterwards; this sweep therefore covers both interpretations.
    target_powers = {
        "to_A_power": float(db.square().mean()),
        "to_P_power": float(dp.square().mean()),
        "to_Parallel_power": float((db + dp).square().mean()),
    }
    scale_sweep = []
    default_power = float((y_default - x).square().mean())
    for label, multiplier in [("x1", 1.0), ("x2", 2.0), ("x4", 4.0),
                              ("x8", 8.0), ("x16", 16.0), ("x32", 32.0)]:
        target = default_power * multiplier * multiplier
        yy = x + (y_default - x) * multiplier
        rec = evaluate(models, x, yy)
        rec.update({"scale": multiplier, "target_residual_power": target,
                    "mode": "multiply_default"})
        scale_sweep.append(rec)
    for label, target in target_powers.items():
        yy, _, d = patfm.fuse(x, db, dp, cfg, scale_to_power=target)
        rec = evaluate(models, x, yy)
        rec.update({"scale": None, "target_residual_power": target,
                    "mode": label, "fuse_diag": d})
        scale_sweep.append(rec)

    # Per-branch amplification: does the A / P codeword survive the mask?
    branch_sweep = {"A_boost": [], "P_boost": []}
    for mult in [1, 2, 4, 8, 16, 32]:
        yy, _, _ = patfm.fuse(x, db * mult, dp, cfg)
        rec = evaluate(models, x, yy)
        rec["multiplier"] = mult
        branch_sweep["A_boost"].append(rec)
    for mult in [1, 2, 4, 8, 16, 32]:
        yy, _, _ = patfm.fuse(x, db, dp * mult, cfg)
        rec = evaluate(models, x, yy)
        rec["multiplier"] = mult
        branch_sweep["P_boost"].append(rec)

    # One-factor-at-a-time mask-constant sensitivity.
    grid = [
        ("default", {}),
        ("rho_0.0", {"rho": 0.0}),
        ("rho_0.25", {"rho": 0.25}),
        ("rho_0.75", {"rho": 0.75}),
        ("rho_1.0", {"rho": 1.0}),
        ("lsnr_lo_-12", {"lsnr_lo_db": -12.0}),
        ("lsnr_lo_0", {"lsnr_lo_db": 0.0}),
        ("lsnr_hi_0", {"lsnr_hi_db": 0.0}),
        ("lsnr_hi_6", {"lsnr_hi_db": 6.0}),
        ("lsnr_hi_24", {"lsnr_hi_db": 24.0}),
        ("quiet_amp_0.001", {"quiet_amp": 0.001}),
        ("quiet_amp_0.1", {"quiet_amp": 0.1}),
        ("smooth_1", {"smooth_kernel": 1}),
        ("smooth_5", {"smooth_kernel": 5}),
        ("tonal_0.0", {"tonal_offset": 0.0}),
        ("tonal_1.0", {"tonal_offset": 1.0}),
        ("rho_0.0_lsnr_hi_0", {"rho": 0.0, "lsnr_hi_db": 0.0}),
        ("rho_0.25_lsnr_hi_0", {"rho": 0.25, "lsnr_hi_db": 0.0}),
        ("rho_0.75_lsnr_hi_0", {"rho": 0.75, "lsnr_hi_db": 0.0}),
        ("rho_1.0_lsnr_hi_0", {"rho": 1.0, "lsnr_hi_db": 0.0}),
        ("rho_0.0_lo_-12_hi_0", {"rho": 0.0, "lsnr_lo_db": -12.0, "lsnr_hi_db": 0.0}),
        ("rho_0.5_lo_-12_hi_0", {"rho": 0.5, "lsnr_lo_db": -12.0, "lsnr_hi_db": 0.0}),
        ("rho_1.0_lo_-12_hi_0", {"rho": 1.0, "lsnr_lo_db": -12.0, "lsnr_hi_db": 0.0}),
    ]
    config_sweep = []
    for label, kwargs in grid:
        c = replace(cfg, **kwargs)
        mi = mask_inputs(x, c)
        yy, _, d = patfm.fuse(x, db, dp, c)
        rec = evaluate(models, x, yy)
        rec.update({
            "label": label,
            "kwargs": kwargs,
            "mask_a_mean": round(float(mi["m_a"].mean()), 6),
            "mask_p_mean": round(float(mi["m_p"].mean()), 6),
            "mask_sum_mean": round(float((mi["m_a"] + mi["m_p"]).mean()), 6),
            "mask_sum_max": round(float((mi["m_a"] + mi["m_p"]).max()), 6),
            "capacity_mean": round(float(mi["capacity"].mean()), 6),
            "quiet_gate_mean": round(float(mi["quiet_gate"].mean()), 6),
            "fuse_diag": d,
        })
        config_sweep.append(rec)

    # Correlation between mask level and residual SNR across the config grid.
    sums = np.array([r["mask_sum_mean"] for r in config_sweep])
    snrs = np.array([r["snr_db"] for r in config_sweep])
    if len(sums) > 2 and sums.std() > 0 and snrs.std() > 0:
        corr_sum_snr = float(np.corrcoef(sums, snrs)[0, 1])
    else:
        corr_sum_snr = None

    return {
        "sample": sample,
        "duration_sec": round(x.shape[-1] / C.SR, 4),
        "residual_power_original": residuals["residual_power"],
        "default_config": cfg.as_dict(),
        "mask_stats": {
            "m_a": tstats(masks_in["m_a"]),
            "m_p": tstats(masks_in["m_p"]),
            "m_sum": tstats(masks_in["m_a"] + masks_in["m_p"]),
            "capacity": tstats(masks_in["capacity"]),
            "capacity_raw": tstats(masks_in["capacity_raw"]),
            "quiet_gate": tstats(masks_in["quiet_gate"]),
            "tonal": tstats(masks_in["tonal"]),
            "diag": diag,
        },
        "branch_metrics": branch_metrics(x, db, dp, masks_in, cfg),
        "baselines": baselines,
        "scale_sweep": scale_sweep,
        "branch_sweep": branch_sweep,
        "config_sweep": config_sweep,
        "config_sum_snr_correlation": (
            round(corr_sum_snr, 6) if corr_sum_snr is not None else None),
        "fuse_diag": fuse_diag,
    }


def write_markdown(doc: dict, path: Path) -> None:
    lines = ["# PA-TFM diagnosis summary", "",
             f"generated_at: {doc['generated_at_end']}", "",
             "Default config is this project's own choice; all sensitivity "
             "results are independent diagnostics, not paper reproduction.", ""]
    for clip in doc["clips"]:
        lines += [f"## {clip['sample']['id']} ({clip['duration_sec']}s)", ""]
        ms = clip["mask_stats"]
        lines += [
            "Mask means: A={:.4f}, P={:.4f}, sum={:.4f}, capacity={:.4f}, "
            "quiet_gate={:.4f}".format(
                ms["m_a"]["mean"], ms["m_p"]["mean"], ms["m_sum"]["mean"],
                ms["capacity"]["mean"], ms["quiet_gate"]["mean"]),
            "",
            "| variant | SNR dB | A presence | A bit acc | P conf |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, rec in clip["baselines"].items():
            lines.append(
                f"| {name} | {rec['snr_db']:.3f} | {rec['A_presence']:.4f} | "
                f"{rec['A_bit_acc']:.3f} | {rec['P_confidence']:.4f} |")
        bm = clip["branch_metrics"]
        lines += [
            "",
            "Branch metrics: A rms={:.5f}, P rms={:.5f}, sum rms={:.5f}, "
            "cancellation={:.3f}, corr(sum,A)={:.3f}, corr(sum,P)={:.3f}, "
            "STFT power ratio A={:.4f}, P={:.4f}".format(
                bm["branch_A_residual_rms"], bm["branch_P_residual_rms"],
                bm["sum_branch_residual_rms"], bm["cancellation_ratio"],
                bm["corr_sum_with_A"], bm["corr_sum_with_P"],
                bm["branch_A_power_ratio_stft"], bm["branch_P_power_ratio_stft"]),
            "",
            "| scale / boost | SNR dB | A presence | A bit acc | P conf |",
            "|---|---:|---:|---:|---:|",
        ]
        for rec in clip["scale_sweep"]:
            label = rec["mode"] if rec.get("mode") != "multiply_default" else f"x{rec['scale']:g}"
            lines.append(
                f"| {label} | {rec['snr_db']:.3f} | {rec['A_presence']:.4f} | "
                f"{rec['A_bit_acc']:.3f} | {rec['P_confidence']:.4f} |")
        for group in ("A_boost", "P_boost"):
            for rec in clip["branch_sweep"][group]:
                lines.append(
                    f"| {group} x{rec['multiplier']} | {rec['snr_db']:.3f} | "
                    f"{rec['A_presence']:.4f} | {rec['A_bit_acc']:.3f} | "
                    f"{rec['P_confidence']:.4f} |")
        lines += [
            "",
            "| config | sum mask | SNR dB | A presence | A bit acc | P conf |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for rec in clip["config_sweep"]:
            lines.append(
                f"| {rec['label']} | {rec['mask_sum_mean']:.4f} | {rec['snr_db']:.3f} | "
                f"{rec['A_presence']:.4f} | {rec['A_bit_acc']:.3f} | "
                f"{rec['P_confidence']:.4f} |")
        lines += ["", f"mask-sum vs SNR correlation: {clip['config_sum_snr_correlation']}", ""]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="+", default=DEFAULT_IDS)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    manifest = json.loads((REPO / "data/bench/manifest.json").read_text())
    rows = {row["id"]: row for row in manifest["samples"]["test"]}
    samples = [rows[i] for i in args.ids]

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print("[load] models", flush=True)
    models = C.load_models(load_mask=False, threads=args.threads)
    doc = {
        "schema": "a045.patfm_diagnosis.v1",
        "generated_at": utc_now(),
        "identity": (
            "Read-only diagnosis of this project's Eq.4 implementation. "
            "PatfmConfig constants are self-chosen; no threshold or training."
        ),
        "environment": run_smoke.environment(),
        "model_load_seconds": models.load_seconds,
        "clips": [],
    }

    for index, sample in enumerate(samples):
        print(f"[clip {index + 1}/{len(samples)}] {sample['id']}", flush=True)
        try:
            doc["clips"].append(run_clip(models, sample))
        except Exception as exc:
            import traceback
            doc.setdefault("failures", []).append({
                "sample_id": sample["id"],
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
            print(f"[fail] {sample['id']}: {exc}", flush=True)
        doc["elapsed_seconds"] = round(time.time() - started, 4)
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=2))
        print(f"[checkpoint] {out}", flush=True)

    doc["generated_at_end"] = utc_now()
    doc["elapsed_seconds"] = round(time.time() - started, 4)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2))
    md = out.with_suffix(".md")
    write_markdown(doc, md)
    print(f"[out] {out}", flush=True)
    print(f"[out] {md}", flush=True)
    print(f"[time] {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()