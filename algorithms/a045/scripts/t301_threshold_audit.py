"""T301: audit what the published detection thresholds actually mean.

Three questions are answered with measurements only:

  1. Is our PerTh score the same quantity the author calibrated?
     evaluate.py:94-107 is reproduced here and the recorded g4 values are
     re-derived as a regression check.
  2. Are the numbers in results/latent600.json internally consistent with the
     protocol in metrics.py (_lowest_threshold / calibrated_any)?  This is an
     arithmetic audit of the author's own published file, not a re-measurement.
  3. Is the clean clip's P = 0.3509 a stable property of that clip or a
     knife-edge number?  Windows, shifts and durations of the *same recording*
     are measured.  They are NOT independent negatives and are never counted
     as an FPR sample.

No threshold is fitted or moved anywhere in this script.
"""
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
WORKTREE = REPO / "history-cebe3e6"
if not WORKTREE.is_dir():
    WORKTREE = REPO.parent / "history-cebe3e6"
UPSTREAM_SRC = WORKTREE / "src"
SR = 16000
CONVERTED = {
    "generator": REPO / "weights/converted/generator_base.restricted.pt",
    "detector": REPO / "weights/converted/detector_base.restricted.pt",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_models():
    from audioseal import AudioSeal
    base_gen = AudioSeal.load_generator(str(CONVERTED["generator"]), nbits=16)
    adapted_gen = AudioSeal.load_generator(str(CONVERTED["generator"]), nbits=16)
    adapted_gen.load_state_dict(torch.load(REPO / "weights/generator.pt",
                                           map_location="cpu", weights_only=True))
    original_detector = AudioSeal.load_detector(str(CONVERTED["detector"]), nbits=16)
    detector = AudioSeal.load_detector(str(CONVERTED["detector"]), nbits=16)
    detector.load_state_dict(torch.load(REPO / "weights/detector.pt",
                                         map_location="cpu", weights_only=True))
    import perth
    pm = perth.PerthImplicitWatermarker(device="cpu")
    pm.perth_net.eval()
    for m in (base_gen, adapted_gen, detector, original_detector):
        m.eval()
    return base_gen, adapted_gen, detector, original_detector, pm


def score_all(detector, original_detector, pm, wave):
    """evaluate.py:94-107 verbatim, plus the rounded variant for contrast."""
    from audioseal_st.models import audioseal_outputs
    presence, _bits = audioseal_outputs(detector, wave)
    out = {"A": float(presence.mean())}
    out["A_original"] = float(audioseal_outputs(original_detector, wave)[0].mean())
    raw = pm.get_watermark(wave.flatten().cpu().numpy(), sample_rate=SR, round=False)
    hard = pm.get_watermark(wave.flatten().cpu().numpy(), sample_rate=SR, round=True)
    out["P"] = float(np.asarray(raw).mean())
    out["P_rounded"] = float(np.asarray(hard).mean())
    out["P_return_shape"] = list(np.asarray(raw).shape)
    out["P_min"] = float(np.asarray(raw).min())
    out["P_max"] = float(np.asarray(raw).max())
    return out


def audit_latent600(path: Path):
    """Check the published numbers against the protocol that produced them.

    metrics.py:21-26 -> threshold is one representable step above the
    (n - budget)-th order statistic of the calibration negatives, scores use
    >=, so calibration_fpr <= budget/n.  tpr/fpr are means over n_eval=500.
    """
    data = json.loads(path.read_text())
    n_cal, n_eval = data["n_cal"], data["n_eval"]
    rows = []
    for r in data["results"]:
        if r["attack"] != "NA":
            continue
        row = {"method": r["method"]}
        for name, d in r["independent_calibration_detectors"].items():
            row[name] = {
                "threshold": d["threshold"],
                "tpr": d["tpr"], "fpr": d["fpr"], "calibration_fpr": d["calibration_fpr"],
                "tpr_multiples_of_1_over_neval": abs(d["tpr"] * n_eval - round(d["tpr"] * n_eval)) < 1e-9,
                "fpr_multiples_of_1_over_neval": abs(d["fpr"] * n_eval - round(d["fpr"] * n_eval)) < 1e-9,
                "cal_fpr_multiples_of_1_over_ncal": abs(d["calibration_fpr"] * n_cal - round(d["calibration_fpr"] * n_cal)) < 1e-9,
                "eval_over_cal_fpr_ratio": (None if d["calibration_fpr"] == 0
                                            else round(d["fpr"] / d["calibration_fpr"], 3)),
                "fpr_count_on_eval": round(d["fpr"] * n_eval, 6),
                "calibration_count": round(d["calibration_fpr"] * n_cal, 6),
            }
        a = r["independent_calibration_any"]
        row["any"] = {"thresholds": a["thresholds"], "tpr": a["tpr"], "fpr": a["fpr"],
                      "calibration_fpr": a["calibration_fpr"],
                      "fpr_count_on_eval": round(a["fpr"] * n_eval, 6),
                      "bonferroni_budget_each_detector": int(0.01 * n_cal / 2)}
        row["single_detector_budget"] = int(0.01 * n_cal)
        rows.append(row)
    return {"n_cal": n_cal, "n_eval": n_eval, "NA_rows": rows}


def main():
    torch.set_num_threads(2)
    started = time.time()
    if str(UPSTREAM_SRC) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_SRC))
    base_gen, adapted_gen, detector, original_detector, pm = load_models()

    from audioseal_st.attacks import transform
    from audioseal_st.quiet_methods_v2 import constrain

    # Published NA operating points, parsed from the author's own results file
    # (evaluate.py:162 fixes the column order as ['A', 'P'] for the Any rule).
    provenance = audit_latent600(WORKTREE / "results/latent600.json")
    na_at_a1 = next(r for r in provenance["NA_rows"] if r["method"] == "AT_a1")
    thr = {c: na_at_a1[c]["threshold"] for c in ("A", "P", "A_original")}
    any_thr = na_at_a1["any"]["thresholds"]

    full_path = REPO / "data/raw/jfk_original.wav"
    crop_path = REPO / "data/utterance/speech_6s.wav"
    full, sr_full = sf.read(full_path, dtype="float32", always_2d=True)
    six, sr_six = sf.read(crop_path, dtype="float32", always_2d=True)
    assert sr_full == sr_six == SR, (sr_full, sr_six)
    x = torch.from_numpy(six.mean(1)).view(1, 1, -1)
    n = x.shape[-1]

    def window(seconds, start=0.0):
        a, b = int(start * SR), int((start + seconds) * SR)
        seg = torch.from_numpy(full.mean(1)[a:b].copy()).view(1, 1, -1)
        return F.pad(seg[..., :int(seconds * SR)], (0, max(0, int(seconds * SR) - seg.shape[-1])))

    # ---- 1. NA is the identity; the score path is deterministic ----
    na_identity = bool(torch.equal(transform(x, "NA", st=None, seed=1), x))
    with torch.inference_mode():
        s1 = score_all(detector, original_detector, pm, x)
        s2 = score_all(detector, original_detector, pm, x)
    deterministic = all(s1[k] == s2[k] for k in ("A", "A_original", "P"))

    g4 = json.loads((REPO / "evidence/g4_run.json").read_text())["scores"]
    regression = {"g4_clean": {k: g4["clean"][k] for k in ("A", "A_original", "P")},
                  "t301_clean": {k: s1[k] for k in ("A", "A_original", "P")},
                  "match": all(abs(g4["clean"][k] - s1[k]) < 1e-12 for k in ("A", "A_original", "P"))}

    # ---- 2. per-condition scores, with the rounded hard decision next to it ----
    with torch.inference_mode():
        da = constrain(x, adapted_gen.get_watermark(x, SR, message=torch.tensor([[float(b) for b in "1010000001000101"]])), "calibrated")
        da = (x + da).clamp(-1, 1) - x
    conditions = {"clean": x}
    # rebuild the same three waves from the accepted run, in float, without WAV round-trip
    from audioseal_st.models import MaskNet
    mask = MaskNet(**json.loads((WORKTREE / "configs" / "masknet.json").read_text()))
    mask.load_state_dict(torch.load(REPO / "weights/masknet.pt", map_location="cpu", weights_only=True), strict=True)
    mask.eval()
    with torch.inference_mode():
        msg = torch.tensor([[float(b) for b in "1010000001000101"]])
        db = (x + base_gen.get_watermark(x, SR, message=msg)).clamp(-1, 1) - x
        da = da * (db.square().mean(-1, keepdim=True)
                   / da.square().mean(-1, keepdim=True).clamp_min(1e-12)).sqrt().clamp(max=1)
        px = np.asarray(pm.apply_watermark(x.flatten().cpu().numpy(), sample_rate=SR),
                        dtype=np.float32).reshape(-1)
        dp = torch.from_numpy(np.pad(px[:n], (0, max(0, n - len(px))))).view(1, 1, -1) - x
        m = mask(x)
        waves = {"A_only": x + da, "P_only": x + dp,
                 "MaskNet_AT_P": x + m[:, :1] * da + m[:, 1:2] * dp,
                 "Parallel": x + da + dp}
        conditions.update({k: v.clamp(-1, 1) for k, v in waves.items()})
        per_condition = {k: score_all(detector, original_detector, pm, v) for k, v in conditions.items()}

    verdict = {}
    for k, s in per_condition.items():
        verdict[k] = {
            "A_over_threshold": s["A"] >= thr["A"],
            "P_over_threshold": s["P"] >= thr["P"],
            "A_original_over_threshold": s["A_original"] >= thr["A_original"],
            "any_rule_declares_watermarked": (s["A"] >= any_thr[0]) or (s["P"] >= any_thr[1]),
        }

    # ---- 3. is the clean score stable, or knife-edge? (same recording) ----
    sweeps = {}
    torch.manual_seed(20260913)          # evaluate.py:63, so the dither draw is reproducible
    with torch.inference_mode():
        for label, seg in (("6s_at_0s", window(6, 0)), ("6s_at_2s", window(6, 2)),
                           ("3s_at_0s", window(3, 0)), ("9s_at_0s", window(9, 0)),
                           ("11s_full", torch.from_numpy(full.mean(1).copy()).view(1, 1, -1)),
                           ("shift_1sample", F.pad(x.flatten()[1:].view(1, 1, -1), (0, 1))),
                           ("shift_10ms", F.pad(x.flatten()[160:].view(1, 1, -1), (0, 160))),
                           ("gain_-0.01dB", x * 10 ** (-0.01 / 20)),
                           ("gain_-0.1dB", x * 10 ** (-0.1 / 20)),
                           ("dither_1e-4", x + 1e-4 * torch.randn(x.shape).double().float())):
            sweeps[label] = score_all(detector, original_detector, pm, seg)
        # does the AudioSeal residual alone inflate the PerTh presence head?
        interference = {}
        for factor in (0.25, 0.5, 1.0, 2.0):
            s = score_all(detector, original_detector, pm, (x + factor * da).clamp(-1, 1))
            interference[f"da_x{factor}"] = {"P": s["P"], "A": s["A"],
                                             "residual_power": float((factor * da).square().mean()),
                                             "P_over_threshold": s["P"] >= thr["P"]}

    sweep_values = {k: v["P"] for k, v in sweeps.items()}
    sweep_over = sorted(k for k, value in sweep_values.items() if value >= thr["P"])
    result = {
        "run_command": ".venv/bin/python scripts/t301_threshold_audit.py",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": subprocess_git(),
        "findings": {
            "clean_P": per_condition["clean"]["P"],
            "published_NA_P_threshold": thr["P"],
            "clean_crosses_published_threshold": per_condition["clean"]["P"] >= thr["P"],
            "clean_P_rounded_by_perth_native_boundary_0p5": per_condition["clean"]["P_rounded"],
            "windows_of_same_recording_crossing_threshold": sweep_over,
            "clean_window_P_min_max": [min(sweep_values.values()), max(sweep_values.values())],
            "A_only_P": per_condition["A_only"]["P"],
            "A_only_crosses_P_threshold": per_condition["A_only"]["P"] >= thr["P"],
            "author_eval_fpr_at_that_threshold": na_at_a1["P"]["fpr"],
            "author_calibration_fpr_target": na_at_a1["P"]["calibration_fpr"],
            "author_P_tpr_for_A_only_watermark": na_at_a1["P"]["tpr"],
            "author_any_rule": {"fpr": na_at_a1["any"]["fpr"],
                                "calibration_fpr": na_at_a1["any"]["calibration_fpr"],
                                "thresholds": na_at_a1["any"]["thresholds"]},
            "author_eval_over_calibration_fpr_ratio": na_at_a1["P"]["eval_over_cal_fpr_ratio"],
        },
        "upstream": {"worktree": str(WORKTREE), "commit": "cebe3e6",
                     "results_sha256": sha256(WORKTREE / "results/latent600.json"),
                     "evaluate_sha256": sha256(UPSTREAM_SRC / "audioseal_st/evaluate.py"),
                     "metrics_sha256": sha256(UPSTREAM_SRC / "audioseal_st/metrics.py"),
                     "attacks_sha256": sha256(UPSTREAM_SRC / "audioseal_st/attacks.py")},
        "audio": {"original_sha256": sha256(full_path), "crop_sha256": sha256(crop_path),
                  "sample_rate": SR, "seconds_used": n / SR},
        "weights": {str(p.relative_to(REPO)): sha256(p) for p in
                    (REPO / "weights/generator.pt", REPO / "weights/detector.pt",
                     REPO / "weights/masknet.pt", CONVERTED["generator"], CONVERTED["detector"])},
        "environment": {"torch": torch.__version__, "threads": torch.get_num_threads(),
                        "cuda": torch.cuda.is_available(),
                        "dependency_versions": dependency_versions(),
                        "unpinned_on_score_path": {
                            "librosa": "PerTh get_watermark resamples 16k->32k with librosa.resample(polyphase); "
                                       "requirements-tested.txt does not pin it and resemble-perth declares no install_requires",
                            "scipy": "reached through librosa, unpinned by the author"}},
        "score_definition_audit": {
            "upstream_call": "evaluate.py:99-102 pm.get_watermark(..., sample_rate=16000, round=False) then np.asarray(...).mean()",
            "na_attack_is_identity": na_identity,
            "score_is_deterministic": deterministic,
            "regression_against_g4": regression,
            "perth_return_shape": per_condition["clean"]["P_return_shape"],
            "perth_decoder_output": "single float per clip: model/decoder.py combines slow/normal/fast branches into (B,) presence confidence",
            "round_false_used": True,
            "round_true_would_give": {k: v["P_rounded"] for k, v in per_condition.items()},
        },
        "threshold_provenance": provenance,
        "per_condition_scores": per_condition,
        "threshold_verdict": verdict,
        "clean_stability_same_recording": sweeps,
        "audioseal_residual_on_perth_head": interference,
        "interpretation_limits": [
            "Windows, shifts, gains and dither of the SAME recording are not independent negatives; "
            "they measure content sensitivity of the PerTh presence head and must never be counted as N.",
            "No FPR or TPR is estimated anywhere in this run; no threshold was fitted, moved or re-selected.",
            "The published thresholds are the author's own numbers from n_cal=1000 / n_eval=500 on a corpus "
            "we do not have, so crossing one here is an observation about this clip, not a validation of the operating point.",
            "PerTh's native decision boundary is 0.5 (round=True); the published 1%-FPR threshold 0.2408 is lower by design.",
        ],
    }
    out_path = REPO / "evidence/t301_threshold_audit.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps({"per_condition": {k: {kk: round(vv, 6) if isinstance(vv, float) else vv
                                            for kk, vv in v.items() if kk != "P_return_shape"}
                                   for k, v in per_condition.items()},
                      "clean_sweep_P": {k: round(v["P"], 6) for k, v in sweeps.items()},
                      "interference": {k: round(v["P"], 6) for k, v in interference.items()},
                      "elapsed": round(time.time() - started, 2),
                      "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                      "evidence": str(out_path)}, indent=2))


def dependency_versions():
    from importlib.metadata import PackageNotFoundError, version
    names = ("torch", "torchaudio", "numpy", "soundfile", "audioseal", "resemble-perth",
             "librosa", "scipy", "omegaconf", "julius")
    out = {}
    for name in names:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def subprocess_git():
    import subprocess
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    main()
