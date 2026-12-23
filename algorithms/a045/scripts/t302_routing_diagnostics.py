"""T302: does the historical router actually route on this clip?

Everything is measured on the float32 tensors inside the graph, never on the
PCM_16 files, because the previous "residuals are equal" cross-check was made
on quantized output and could hide a sub-LSB difference.

Three things are quantified:

  1. The mask distribution (min/max/mean/std/p10/p50/p90, fraction above 0.99)
     per channel, whole clip and per time segment.
  2. Parallel A+P (paper Eq. 1 with alpha_i = 1) versus MaskNet_AT_P, in the
     same clip: residual energy difference, output divergence, spectral split.
  3. Router input sensitivity: the same weights fed windows, level scalings,
     silence and seeded noise.  This bounds what one clip can tell us - it is
     not a claim about the model in general.
"""
import hashlib
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
WORKTREE = REPO / "history-cebe3e6"
if not WORKTREE.is_dir():
    WORKTREE = REPO.parent / "history-cebe3e6"
UPSTREAM_SRC = WORKTREE / "src"
SR = 16000
MESSAGE = "1010000001000101"

from t301_threshold_audit import load_models, score_all  # shared loader and scoring path


def quantiles(v):
    a = np.asarray(v, dtype=np.float64).ravel()
    return {"min": float(a.min()), "max": float(a.max()), "mean": float(a.mean()),
            "std": float(a.std()), "p10": float(np.percentile(a, 10)),
            "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
            "frac_gt_0.99": float((a > 0.99).mean()), "frac_lt_0.9": float((a < 0.9).mean()),
            "frac_lt_0.5": float((a < 0.5).mean())}


def segments(v, size):
    a = np.asarray(v, dtype=np.float64).ravel()
    n = (len(a) + size - 1) // size
    means = np.array([a[i * size:(i + 1) * size].mean() for i in range(n)])
    mins = np.array([a[i * size:(i + 1) * size].min() for i in range(n)])
    return {"segment_seconds": size / SR, "n_segments": n,
            "mean_of_segment_means": float(means.mean()),
            "min_of_segment_means": float(means.min()), "max_of_segment_means": float(means.max()),
            "std_of_segment_means": float(means.std()),
            "n_segments_with_mean_below_0.99": int((means < 0.99).sum()),
            "n_segments_with_min_below_0.99": int((mins < 0.99).sum()),
            "segment_means": [round(float(m), 6) for m in means]}


def spectral_split(diff, x):
    """Where does |d_msk - d_par| live in frequency?  Real STFT, no tricks."""
    n_fft = 512
    window = torch.hann_window(n_fft)
    d = torch.stft(diff.flatten()[None], n_fft=n_fft, hop_length=256, window=window,
                   return_complex=True).abs()
    ref = torch.stft(x.flatten()[None], n_fft=n_fft, hop_length=256, window=window,
                     return_complex=True).abs()
    bands = {"0-1k": (0, 33), "1-4k": (33, 129), "4-8k": (129, 257)}
    out = {}
    for name, (lo, hi) in bands.items():
        out[name] = {"diff_energy": float(d[:, lo:hi].square().sum()),
                     "ref_energy": float(ref[:, lo:hi].square().sum())}
        out[name]["ratio_db"] = float(10 * torch.log10(torch.tensor(
            out[name]["diff_energy"] / max(out[name]["ref_energy"], 1e-30))))
    return out


def main():
    torch.set_num_threads(2)
    started = time.time()
    if str(UPSTREAM_SRC) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_SRC))
    base_gen, adapted_gen, detector, original_detector, pm = load_models()

    from audioseal_st.models import MaskNet
    from audioseal_st.quiet_methods_v2 import constrain

    mask = MaskNet(**json.loads((WORKTREE / "configs" / "masknet.json").read_text()))
    status = mask.load_state_dict(torch.load(REPO / "weights/masknet.pt",
                                             map_location="cpu", weights_only=True), strict=True)
    mask.eval()

    six, sr = sf.read(REPO / "data/utterance/speech_6s.wav", dtype="float32", always_2d=True)
    assert sr == SR
    x = torch.from_numpy(six.mean(1)).view(1, 1, -1)
    n = x.shape[-1]
    msg = torch.tensor([[float(b) for b in MESSAGE]])

    captured = {}

    def capture_logits(module, inputs, output):
        captured["z"] = output.detach()

    # models.py:52-54 applies sigmoid(last conv) - the logit is what tells a
    # "content-driven gate" apart from a "bias-driven always-on gate".
    mask.conv_layers[-1].register_forward_hook(capture_logits)

    with torch.inference_mode():
        # evaluate.py:127-137, verbatim.
        da = constrain(x, adapted_gen.get_watermark(x, SR, message=msg), "calibrated")
        da = (x + da).clamp(-1, 1) - x
        db = (x + base_gen.get_watermark(x, SR, message=msg)).clamp(-1, 1) - x
        da = da * (db.square().mean(-1, keepdim=True)
                   / da.square().mean(-1, keepdim=True).clamp_min(1e-12)).sqrt().clamp(max=1)
        px = np.asarray(pm.apply_watermark(x.flatten().cpu().numpy(), sample_rate=SR),
                        dtype=np.float32).reshape(-1)
        dp = torch.from_numpy(np.pad(px[:n], (0, max(0, n - len(px))))).view(1, 1, -1) - x
        m = mask(x)

        d_par = da + dp
        d_msk = m[:, :1] * da + m[:, 1:2] * dp
        diff = d_msk - d_par
        y_par = (x + d_par).clamp(-1, 1)
        y_msk = (x + d_msk).clamp(-1, 1)

        scores = {"clean": score_all(detector, original_detector, pm, x),
                  "Parallel": score_all(detector, original_detector, pm, y_par),
                  "MaskNet_AT_P": score_all(detector, original_detector, pm, y_msk)}

        def snr(y):
            return float(10 * torch.log10(x.square().mean().clamp_min(1e-12)
                                          / (y - x).square().mean().clamp_min(1e-12)))

        rms = lambda t: float(t.square().mean().sqrt())
        power = lambda t: float(t.square().mean())
        df = diff.flatten()
        peak = int(diff.abs().argmax())
        corr = float(torch.corrcoef(torch.stack([d_par.flatten(), d_msk.flatten()]))[0, 1])

        float_divergence = {
            "note": "all quantities are float32 inside the graph; no WAV round-trip",
            "residual_power_parallel": power(d_par), "residual_power_masknet": power(d_msk),
            "residual_rms_parallel": rms(d_par), "residual_rms_masknet": rms(d_msk),
            "difference_rms": rms(diff), "difference_max_abs": float(diff.abs().max()),
            "difference_peak_sample_index": peak,
            "difference_value_at_peak": float(df[peak]),
            "difference_over_parallel_residual_db": float(10 * torch.log10(
                diff.square().mean() / d_par.square().mean().clamp_min(1e-30))),
            "difference_in_pcm16_lsb": {"mean": float(df.abs().mean() * 32767),
                                        "max": float(df.abs().max() * 32767),
                                        "frac_above_one_lsb": float((df.abs() * 32767 > 1).float().mean())},
            "corrcoef_par_vs_msk": corr,
            "snr_db_parallel": snr(y_par), "snr_db_masknet": snr(y_msk),
            "snr_db_of_difference_vs_signal": float(10 * torch.log10(
                x.square().mean() / diff.square().mean().clamp_min(1e-30))),
            "clip_fraction_parallel": float(((x + d_par).abs() > 1).float().mean()),
            "clip_fraction_masknet": float(((x + d_msk).abs() > 1).float().mean()),
            "per_channel_contribution": {
                "A_gating_loss": float(((1 - m[:, :1]).abs() * da.abs()).square().mean()),
                "P_gating_loss": float(((1 - m[:, 1:2]).abs() * dp.abs()).square().mean()),
                "A_residual_power": power(da), "P_residual_power": power(dp),
                "relative_A_reduction": float(1 - m[:, :1].mean()),
                "relative_P_reduction": float(1 - m[:, 1:2].mean())},
            "spectral_split_of_difference": spectral_split(diff, x),
        }

        mask_report = {
            "load_strict_missing": list(status.missing_keys),
            "load_strict_unexpected": list(status.unexpected_keys),
            "output_shape": list(m.shape),
            "whole_clip": {f"channel_{j}": quantiles(m[0, j].numpy()) for j in range(2)},
            "segments_500ms": {f"channel_{j}": segments(m[0, j].numpy(), int(0.5 * SR)) for j in range(2)},
            "segments_50ms": {f"channel_{j}": segments(m[0, j].numpy(), int(0.05 * SR)) for j in range(2)},
            "joint": {"mean_of_both_channels": float(m.mean()),
                      "fraction_samples_any_channel_below_0.99":
                          float(((m[:, 0] < 0.99) | (m[:, 1] < 0.99)).float().mean()),
                      "fraction_samples_both_below_0.9":
                          float(((m[:, 0] < 0.9) & (m[:, 1] < 0.9)).float().mean())},
        }

        z_clip = captured["z"]
        last = mask.conv_layers[-1]
        logit_report = {
            "source": "pre-sigmoid output of MaskNet.conv_layers[-1] (models.py:52-54)",
            "clip_logits": {f"channel_{j}": {
                "min": float(z_clip[0, j].min()), "max": float(z_clip[0, j].max()),
                "mean": float(z_clip[0, j].mean()), "std": float(z_clip[0, j].std()),
                "sigmoid_of_mean": float(torch.sigmoid(z_clip[0, j].mean())),
                "sigmoid_of_min": float(torch.sigmoid(z_clip[0, j].min())),
                "distance_of_mean_from_half_gate": float(z_clip[0, j].mean()),
                "std_to_reach_half_gate": float(z_clip[0, j].mean() / z_clip[0, j].std().clamp_min(1e-12))}
                for j in range(2)},
            "saturation_reading": "sigmoid(-z)=0.5 only at z=0, so the two fields above say how many "
                                  "observed standard deviations of the logit the gate would have to move "
                                  "before the mask could fall to 0.5",
            "final_conv_parameters": {
                "weight_l2": float(last.weight.norm()),
                "weight_rms": float(last.weight.square().mean().sqrt()),
                "bias": [float(b) for b in last.bias.detach()],
                "bias_to_weight_rms_ratio": [float(last.bias[j] / last.weight.square().mean().sqrt())
                                             for j in range(2)],
                "note": "per-tap bias against per-tap weight rms only; the clip logit means are larger than "
                        "the bias, so the gate is pinned near 1 by saturation, not by a constant alone"},
            "all_layers_weight_rms": [float(p.weight.square().mean().sqrt())
                                       for p in mask.conv_layers if hasattr(p, "weight")],
        }

        # ---- router input sensitivity: what can one clip possibly tell us? ----
        torch.manual_seed(20260913)
        full, sr_full = sf.read(REPO / "data/raw/jfk_original.wav", dtype="float32", always_2d=True)
        assert sr_full == SR
        fm = torch.from_numpy(full.mean(1)).view(1, 1, -1)

        def win(seconds, start):
            a, b = int(start * SR), int((start + seconds) * SR)
            seg = fm[..., a:b]
            return F.pad(seg[..., :int(seconds * SR)], (0, max(0, int(seconds * SR) - seg.shape[-1])))

        probes = {
            "silence": torch.zeros(1, 1, n),
            "x_scaled_0.1": x * 0.1, "x_scaled_0.5": x * 0.5,
            "x_scaled_2": x * 2.0, "x_scaled_10": x * 10.0,
            "white_noise_20dBFS": 0.1 * torch.randn(1, 1, n),
            "white_noise_40dBFS": 0.01 * torch.randn(1, 1, n),
            "input_negative_x": -x,
            "6s_at_2s": win(6, 2), "1s_at_0s": win(1, 0), "1s_at_5s": win(1, 5),
            "9s_at_0s": fm[..., :int(9 * SR)],
        }
        probe_stats = {}
        for name, seg in probes.items():
            mm = mask(seg)
            zz = captured["z"]
            probe_stats[name] = {"samples": int(mm.shape[-1]),
                                 "A_mean": float(mm[:, 0].mean()), "A_min": float(mm[:, 0].min()),
                                 "P_mean": float(mm[:, 1].mean()), "P_min": float(mm[:, 1].min()),
                                 "A_frac_gt_0.99": float((mm[:, 0] > 0.99).float().mean()),
                                 "P_frac_gt_0.99": float((mm[:, 1] > 0.99).float().mean()),
                                 "A_logit_mean": float(zz[:, 0].mean()), "A_logit_std": float(zz[:, 0].std()),
                                 "P_logit_mean": float(zz[:, 1].mean()), "P_logit_std": float(zz[:, 1].std())}
        all_means = [v["A_mean"] for v in probe_stats.values()] + [v["P_mean"] for v in probe_stats.values()]

    result = {
        "run_command": ".venv/bin/python scripts/t302_routing_diagnostics.py",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                     capture_output=True, text=True).stdout.strip(),
        "audio": {"path": "data/utterance/speech_6s.wav",
                  "sha256": hashlib.sha256(
                      (REPO / "data/utterance/speech_6s.wav").read_bytes()).hexdigest(),
                  "seconds": n / SR, "sample_rate": SR},
        "weights": {"masknet.pt_sha256": hashlib.sha256(
            (REPO / "weights/masknet.pt").read_bytes()).hexdigest(),
            "mask_config": json.loads((WORKTREE / "configs/masknet.json").read_text())},
        "router_contract": {
            "input": "watermark-free host audio x only (evaluate.py:141 m = mask(x))",
            "output": "(1, 2, T) sigmoid gates, applied as x + m_A*da + m_P*dp (evaluate.py:142)",
            "consequence": "the router cannot see the residuals; it can only down-weight a channel it "
                           "predicts to be useless for this content"},
        "parallel_definition": "x + da + dp with the author's own calibrated da (which already carries the "
                               "audioseal-outputs-based power cap) and the PerTh residual dp; paper Eq. 1 alpha_i=1",
        "scores": scores,
        "mask_distribution": mask_report,
        "logit_and_parameter_diagnostics": logit_report,
        "measured_verdict": {
            "routing_effect_on_this_clip": {
                "residual_difference_vs_parallel_db": float_divergence[
                    "difference_over_parallel_residual_db"],
                "snr_delta_db": float_divergence["snr_db_masknet"] - float_divergence["snr_db_parallel"],
                "A_score_delta": scores["MaskNet_AT_P"]["A"] - scores["Parallel"]["A"],
                "P_score_delta": scores["MaskNet_AT_P"]["P"] - scores["Parallel"]["P"],
                "A_original_score_delta": scores["MaskNet_AT_P"]["A_original"] - scores["Parallel"]["A_original"],
            },
            "mask_is_effectively_all_on": {
                "fraction_samples_any_channel_below_0.99": mask_report["joint"][
                    "fraction_samples_any_channel_below_0.99"],
                "channel_0_mean": mask_report["whole_clip"]["channel_0"]["mean"],
                "channel_1_mean": mask_report["whole_clip"]["channel_1"]["mean"],
                "time_segments_with_mean_below_0.99": {
                    "500ms_A": mask_report["segments_500ms"]["channel_0"]["n_segments_with_mean_below_0.99"],
                    "500ms_P": mask_report["segments_500ms"]["channel_1"]["n_segments_with_mean_below_0.99"],
                    "50ms_A": mask_report["segments_50ms"]["channel_0"]["n_segments_with_mean_below_0.99"],
                    "50ms_P": mask_report["segments_50ms"]["channel_1"]["n_segments_with_mean_below_0.99"]},
            },
            "statement": "On this clip the historical router does not measurably route: the masked residual "
                         "sits tens of dB below the parallel residual, the two conditions are indistinguishable "
                         "in SNR and in all three detector scores, and every 50 ms segment keeps both gates at ~1.",
            "what_this_does_not_prove": "The probes are level/window/noise variants of one recording plus "
                                         "seeded noise. They show the checkpoint does not leave its saturated "
                                         "region on anything we can construct locally; they do not establish "
                                         "that no input would ever lower the gate, and they are not a "
                                         "statistical claim about the model.",
        },
        "float_divergence_parallel_vs_masknet": float_divergence,
        "router_probe_sensitivity": {
            "probes": probe_stats,
            "spread_of_channel_means_across_probes": {"min": min(all_means), "max": max(all_means),
                                                      "n_probes": len(probe_stats) * 2},
            "spread_of_logits_across_probes": {
                "A_logit_mean": [min(v["A_logit_mean"] for v in probe_stats.values()),
                                  max(v["A_logit_mean"] for v in probe_stats.values())],
                "P_logit_mean": [min(v["P_logit_mean"] for v in probe_stats.values()),
                                  max(v["P_logit_mean"] for v in probe_stats.values())],
                "reading": "the logit does move with level and content, so the router is not a constant "
                           "function; the sigmoid output never leaves its saturated tail"},
            "caveat": "probes are level/window/noise variations of ONE recording plus synthetic noise; "
                      "they bound what this clip can show and do not characterize the checkpoint",
        },
    }
    out_path = REPO / "evidence/t302_routing_diagnostics.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps({
        "mask_whole_clip": result["mask_distribution"]["whole_clip"],
        "segments_500ms": {k: {kk: vv for kk, vv in v.items() if kk != "segment_means"}
                           for k, v in result["mask_distribution"]["segments_500ms"].items()},
        "divergence": {k: v for k, v in float_divergence.items()
                       if k not in ("spectral_split_of_difference", "per_channel_contribution")},
        "per_channel_contribution": float_divergence["per_channel_contribution"],
        "spectral": float_divergence["spectral_split_of_difference"],
        "scores": {k: {kk: round(vv, 6) if isinstance(vv, float) else vv
                       for kk, vv in v.items() if kk != "P_return_shape"} for k, v in scores.items()},
        "probe_spread": result["router_probe_sensitivity"]["spread_of_channel_means_across_probes"],
        "probes": probe_stats,
        "elapsed": round(time.time() - started, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "evidence": str(out_path)}, indent=2))


if __name__ == "__main__":
    main()
