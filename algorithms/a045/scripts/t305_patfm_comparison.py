"""T305: PA-TFM versus direct Parallel and the historical router, one real clip.

Caliber (D016 / D017 / D018): no detection threshold is used anywhere in this
script and no rate is computed.  Everything is reported as

  * objective quantities in the residual domain - SNR, residual power/RMS,
    per-band residual energy, clip fraction, runtime;
  * raw detector outputs, always beside the `clean`, `A_only` and `P_only`
    columns of the same clip, so a number can only be read as a difference.

Variants share one construction: the A residual comes from the adapted
generator and the P residual from PerTh, both shaped by
`audioseal_st.evaluate.py:127-137` verbatim (as in T302), so a difference
between rows is the multiplexer's doing and not a different residual.

PA-TFM here is our own implementation of the paper's Eq. 4 structure with
heuristics the paper never specifies (see PatfmConfig and AUDIT A21); the row
must never be labelled "the paper's PA-TFM result".
"""
import hashlib
import json
import math
import resource
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
WORKTREE = REPO / "history-cebe3e6"
if not WORKTREE.is_dir():
    WORKTREE = REPO.parent / "history-cebe3e6"
UPSTREAM_SRC = WORKTREE / "src"
SR = 16000
MESSAGE = "1010000001000101"

from t301_threshold_audit import (  # noqa: E402
    CONVERTED, dependency_versions, load_models, score_all)
from t302_routing_diagnostics import quantiles, spectral_split  # noqa: E402
import patfm  # noqa: E402

AUDIO = REPO / "data/utterance/speech_6s.wav"
OUT = REPO / "evidence/t305_patfm_comparison.json"

# the paper leaves these open; the sweep is ours, not a parameter search
RHO_SWEEP = (0.0, 0.25, 0.5, 0.75, 1.0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(obj):
    """JSON has no literal for +/-inf; the zero-residual control row has some."""
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def git_state():
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                                    capture_output=True, text=True).stdout.strip())
        return head, dirty
    except OSError:
        return None, None


def objective(name, x, y, embed_s, detect_s, extra=None):
    d = y - x
    power = float(d.square().mean())
    y_clipped = float((y.abs() > 1).float().mean())
    row = {"variant": name,
           "snr_db": float(10 * torch.log10(x.square().mean().clamp_min(1e-12)
                                            / d.square().mean().clamp_min(1e-12))),
           "residual_power": power,
           "residual_rms": float(d.square().mean().sqrt()),
           "max_abs_residual": float(d.abs().max()),
           "output_peak_abs": float(y.abs().max()),
           "clip_fraction": y_clipped,
           "n_samples_above_unit": int((y.abs() > 1).sum()),
           "band_residual_energy": spectral_split(d, x),
           "seconds_to_embed": round(embed_s, 4),
           "seconds_to_score": round(detect_s, 4)}
    if extra:
        row.update(extra)
    return row


def main():
    torch.set_num_threads(2)
    started = time.time()
    if str(UPSTREAM_SRC) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_SRC))
    base_gen, adapted_gen, detector, original_detector, pm = load_models()

    from audioseal_st.models import MaskNet
    from audioseal_st.quiet_methods_v2 import constrain

    mask_net = MaskNet(**json.loads((WORKTREE / "configs" / "masknet.json").read_text()))
    mask_net.load_state_dict(torch.load(REPO / "weights/masknet.pt",
                                        map_location="cpu", weights_only=True), strict=True)
    mask_net.eval()

    six, sr = sf.read(AUDIO, dtype="float32", always_2d=True)
    assert sr == SR
    x = torch.from_numpy(six.mean(1)).view(1, 1, -1)
    n = x.shape[-1]
    msg = torch.tensor([[float(b) for b in MESSAGE]])
    cfg = patfm.PatfmConfig()

    with torch.inference_mode():
        # --- shared residuals, evaluate.py:127-137 verbatim (identical to T302) ---
        t0 = time.time()
        da = constrain(x, adapted_gen.get_watermark(x, SR, message=msg), "calibrated")
        da = (x + da).clamp(-1, 1) - x
        db = (x + base_gen.get_watermark(x, SR, message=msg)).clamp(-1, 1) - x
        da = da * (db.square().mean(-1, keepdim=True)
                   / da.square().mean(-1, keepdim=True).clamp_min(1e-12)).sqrt().clamp(max=1)
        px = np.asarray(pm.apply_watermark(x.flatten().cpu().numpy(), sample_rate=SR),
                        dtype=np.float32).reshape(-1)
        dp = torch.from_numpy(np.pad(px[:n], (0, max(0, n - len(px))))).view(1, 1, -1) - x
        m = mask_net(x)
        embed_residuals_s = time.time() - t0

        variants = {}

        def score_row(row, y):
            t0 = time.time()
            row["scores"] = score_all(detector, original_detector, pm, y)
            row["seconds_to_score"] = round(time.time() - t0, 4)

        # --- controls -----------------------------------------------------------
        y_a, y_p = (x + da).clamp(-1, 1), (x + dp).clamp(-1, 1)
        for key, y, note in (("clean", x, "no watermark at all; reference column"),
                             ("A_only", y_a, "adapted-generator residual alone"),
                             ("P_only", y_p, "PerTh residual alone")):
            variants[key] = objective(key, x, y, 0.0, 0.0, {"note": note})
            score_row(variants[key], y)

        # --- baselines in the paper's own calibers -------------------------------
        d_par = da + dp
        y_par = (x + d_par).clamp(-1, 1)
        t0 = time.time()
        variants["Parallel"] = objective("Parallel", x, y_par, time.time() - t0, 0.0,
                                         {"note": "Eq. 1, alpha_i = 1, no rescaling"})
        score_row(variants["Parallel"], y_par)

        d_msk = m[:, :1] * da + m[:, 1:2] * dp
        y_msk = (x + d_msk).clamp(-1, 1)
        variants["MaskNet_AT_P"] = objective("MaskNet_AT_P", x, y_msk, embed_residuals_s, 0.0,
                                            {"note": "Eq. 5 with the historical router weights",
                                             "mask": {"channel_A": quantiles(m[0, 0].numpy()),
                                                      "channel_P": quantiles(m[0, 1].numpy())}})
        score_row(variants["MaskNet_AT_P"], y_msk)

        # --- PA-TFM -------------------------------------------------------------
        pa_rows = {}
        for rho in RHO_SWEEP:
            rcfg = replace(cfg, rho=rho)
            t0 = time.time()
            y_raw, (m_a, m_p), diag = patfm.fuse(x, da, dp, rcfg)
            fuse_s = time.time() - t0
            y = y_raw.clamp(-1, 1)
            key = f"PA-TFM_rho{rho:g}"
            pa_rows[key] = objective(key, x, y, fuse_s, 0.0, {
                "note": "Eq. 4, our heuristic; clamped to [-1,1] like the baselines",
                "rho": rho,
                "residual_power_before_clamp": diag["residual_power"],
                "clip_fraction_before_clamp": diag["clip_fraction"],
                "mask": {"channel_A": quantiles(m_a.flatten().numpy()),
                         "channel_P": quantiles(m_p.flatten().numpy()),
                         "sum_mean": diag["sum_mean"],
                         "flatness_mean": diag["flatness_mean"],
                         "local_snr_mean_db": diag["local_snr_mean_db"]}})
            score_row(pa_rows[key], y)

        # power-matched control: same masks, residual energy forced to Parallel's
        t0 = time.time()
        y_pm, (m_a, m_p), diag = patfm.fuse(x, da, dp, cfg,
                                            scale_to_power=float(d_par.square().mean()))
        y_pm = y_pm.clamp(-1, 1)
        key = "PA-TFM_rho0.5_power_matched"
        pa_rows[key] = objective(key, x, y_pm, time.time() - t0, 0.0, {
            "note": "our control, not the paper's: fused residual power equals Parallel's",
            "target_residual_power": diag["power_matched_to"],
            "mask": {"channel_A": quantiles(m_a.flatten().numpy()),
                     "channel_P": quantiles(m_p.flatten().numpy())}})
        score_row(pa_rows[key], y_pm)

        variants.update(pa_rows)

    # --- differences, never thresholds ------------------------------------------
    base = variants["clean"]["scores"]
    for key, row in variants.items():
        row["scores_minus_clean"] = {k: round(row["scores"][k] - base[k], 6)
                                     for k in ("A", "A_original", "P")
                                     if k in row["scores"]}
    par = variants["Parallel"]["scores"]
    for key in ("MaskNet_AT_P", "PA-TFM_rho0.5", "PA-TFM_rho0.5_power_matched"):
        variants[key]["scores_minus_parallel"] = {
            k: round(variants[key]["scores"][k] - par[k], 6) for k in ("A", "P")}

    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    head, dirty = git_state()
    payload = {
        "task": "T305 PA-TFM vs Parallel vs historical router on one clip",
        "run_command": ".venv/bin/python scripts/t305_patfm_comparison.py",
        "git_commit": head, "git_worktree_dirty_at_start": dirty,
        "started_utc_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "elapsed_seconds_total": round(time.time() - started, 2),
        "peak_rss_mb": round(mem, 1),
        "caliber": {
            "no_threshold_used": True,
            "no_rate_computed": True,
            "reading": "scores are raw detector outputs; they mean nothing alone and "
                       "are only interpretable against the clean / A_only / P_only "
                       "columns of this same clip (D016, D017).",
            "single_clip": "N = 1 utterance, 6.0 s. No CI, no rate, no ranking claim.",
        },
        "audio": {"path": str(AUDIO), "sha256": sha256(AUDIO), "sample_rate": sr,
                  "samples": n, "seconds": round(n / sr, 3)},
        "message_bits": MESSAGE,
        "weights_sha256": {k: sha256(Path(p)) for k, p in CONVERTED.items()} |
                          {"adapted_generator": sha256(REPO / "weights/generator.pt"),
                           "adapted_detector": sha256(REPO / "weights/detector.pt"),
                           "masknet": sha256(REPO / "weights/masknet.pt")},
        "dependency_versions": dependency_versions(),
        "residual_construction": "evaluate.py:127-137 verbatim, identical to T302 "
                                 "(constrain calibrated -> clamp to [-1,1] -> cap A to the "
                                 "base-generator residual power); PerTh residual from "
                                 "apply_watermark minus x",
        "patfm_config": cfg.as_dict(),
        "patfm_self_set_parameters": {
            "n_fft_hop_window": "512/128/hann - the author's own shaping setting "
                                "(models.py:85-90), the paper does not specify an STFT size",
            "lsnr_lo_db_lsnr_hi_db": "[-6, +12] dB: our own linear ramp for the local-SNR "
                                     "capacity map; the paper only names local SNR as an input",
            "quiet_win_quiet_amp": "513 samples / 0.01: the only audibility numbers the "
                                   "paper discloses are in Eq. 7, borrowed as a gate",
            "tonal_offset": "0.5: our own floor on the flatness share",
            "rho": "0.5 mid-point; rho is the A-share of the fixed weight sum, the paper "
                   "says the sweep is chosen by parameter search, which we did NOT run",
            "smooth_kernel": "3x3 mean with replicate padding: the paper says masks are "
                             "smoothed before iSTFT but gives no kernel",
            "scale_to_power": "our control, not in the paper",
        },
        "variants": variants,
        "rho_sweep_index": list(pa_rows.keys()),
    }
    OUT.write_text(json.dumps(_finite(payload), indent=2, ensure_ascii=False))
    print(f"wrote {OUT}")
    for key, row in variants.items():
        s = row["scores"]
        print(f"{key:34s} SNR {row['snr_db']:6.2f} dB  clip {row['clip_fraction']:.4f}  "
              f"A {s['A']:.4f}  P {s['P']:.4f}  ({row['seconds_to_embed'] + row['seconds_to_score']:.1f} s)")


if __name__ == "__main__":
    main()
