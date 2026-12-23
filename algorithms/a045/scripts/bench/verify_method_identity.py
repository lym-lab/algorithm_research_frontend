"""Verify the identity of every method name used in the next-stage benchmark.

Static checks are file/git facts.  Dynamic checks feed three real test clips
through the historical router and measure whether it behaves like a two-branch
router or like a near-identity copy of direct addition.  No threshold is used.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/bench"))
import common  # noqa: E402

OUT = REPO / "evidence/bench/method_identity.json"
UPSTREAM = Path("/root/research/upstream-masknet")
HISTORY = Path("/root/research/history-cebe3e6")


def run_git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                          text=True, check=True).stdout


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def static_checks() -> dict:
    head = run_git(UPSTREAM, "rev-parse", "HEAD").strip()
    head_subject = run_git(UPSTREAM, "show", "-s", "--format=%s", head).strip()
    tags = [t for t in run_git(UPSTREAM, "tag", "--contains", "cebe3e6").splitlines() if t]
    ancestor = subprocess.run(
        ["git", "-C", str(UPSTREAM), "merge-base", "--is-ancestor", "cebe3e6", "HEAD"]
    ).returncode == 0
    head_text = "\n".join(p.read_text(errors="ignore") for p in
                          (UPSTREAM / "src/masknet_watermark").rglob("*.py"))
    routing = run_git(UPSTREAM, "show", "cebe3e6:src/audioseal_st/evaluate.py")
    routing_line = next((ln.strip() for ln in routing.splitlines()
                         if "MaskNet_AT_P" in ln), None)
    placeholder = run_git(UPSTREAM, "show", "a7e8fc9:src/audioseal_st/train_mask.py")
    readme = run_git(UPSTREAM, "show", "a7e8fc9:README.md")
    readme_lines = [ln.strip() for ln in readme.splitlines()
                    if "MaskNet" in ln and ("placeholder" in ln or "pending" in ln
                                            or "Implemented" in ln)]
    mask_cfg = json.loads((HISTORY / "configs/masknet.json").read_text())
    weights = {}
    for rel in ("weights/generator.pt", "weights/detector.pt", "weights/masknet.pt",
                "weights/converted/generator_base.restricted.pt",
                "weights/converted/detector_base.restricted.pt"):
        p = REPO / rel
        weights[rel] = {"bytes": p.stat().st_size, "sha256": common.sha256_file(p)}
    mask_sd = torch.load(REPO / "weights/masknet.pt", map_location="cpu", weights_only=True)
    mask_params = sum(v.numel() for v in mask_sd.values())
    mask_keys = {k: list(v.shape) for k, v in mask_sd.items()}

    from perth.perth_net.perth_net_implicit import perth_watermarker as pw
    perth_methods = [x for x in dir(pw.PerthImplicitWatermarker) if not x.startswith("_")]
    perth_get = inspect.getsource(pw.PerthImplicitWatermarker.get_watermark)
    perth_apply = inspect.getsource(pw.PerthImplicitWatermarker.apply_watermark)

    import patfm
    patfm_cfg = patfm.PatfmConfig().as_dict()

    return {
        "paper": {
            "arxiv": "2511.02278",
            "version_checked": "v3 (2026-10-05)",
            "title": "Multiplexing Neural Audio Watermarks with Adaptive Routing",
            "authors": ["Zheqi Yuan", "Yucheng Huang", "Guangzhi Sun", "Zengrui Jin", "Chao Zhang"],
            "venue": "Camera-ready accepted at 2026 IEEE Spoken Language Technology Workshop (SLT)",
            "url": "https://arxiv.org/abs/2511.02278v3",
            "license": "CC BY-NC-ND 4.0",
        },
        "github": {
            "head": head,
            "head_subject": head_subject,
            "history_commit": "cebe3e65262795be0e392a993b3eda501b0b4718",
            "history_subject": "Release feature-constrained AudioSeal adaptation and verified evaluation pipeline",
            "tag_containing_history": tags,
            "history_is_ancestor_of_head": ancestor,
            "head_package": "src/masknet_watermark (single-watermark presence package)",
            "head_mentions_perth": head_text.count("Perth") + head_text.count("perth"),
            "head_mentions_audioseal": head_text.count("AudioSeal") + head_text.count("audioseal"),
            "head_dual_residual_routing_line": "MaskNet_AT_P" in head_text,
            "history_routing_line": routing_line,
            "history_has_MaskNet_A_P": "MaskNet_A_P" in routing,
            "train_mask_placeholder_sha256": sha_text(placeholder),
            "train_mask_placeholder_first_line": placeholder.splitlines()[0],
            "train_mask_placeholder_exit_line": next(
                (ln.strip() for ln in placeholder.splitlines() if "Not implemented" in ln), None),
            "readme_a7e8fc9_status_lines": readme_lines,
        },
        "weights": {
            "files": weights,
            "masknet_config": mask_cfg,
            "masknet_parameters": mask_params,
            "masknet_keys": mask_keys,
            "masknet_checkpoint_origin": "GitHub release v0.2.0-latent600 / commit cebe3e6",
        },
        "perth": {
            "public_methods": perth_methods,
            "get_watermark_source": perth_get,
            "apply_watermark_source": perth_apply,
            "independent_detector_present": False,
            "score_definition": "mean of the non-rounded decoder output (scalar per clip)",
            "internal_sample_rate": 32000,
        },
        "patfm": {
            "implementation": "this project's scripts/patfm.py",
            "paper_unspecified_constants": patfm_cfg,
            "status": "independent implementation of Eq.4 structure, not paper numbers",
        },
    }


def mask_dynamic(models: common.Models, sample_ids: list[str]) -> list[dict]:
    rows = []
    for sid in sample_ids:
        row = next(r for r in json.loads((REPO / "data/bench/manifest.json").read_text())
                   ["samples"]["test"] if r["id"] == sid)
        x = common.load_wave(Path(row["wav_path"]))
        res = common.make_residuals(models, x)
        variants = common.build_variants(models, x, res, include_mask=True)
        base = {"sample": sid, "speaker_id": row["speaker_id"],
                "gender": row["gender"], "duration_sec": row["wav_duration_sec"]}
        for label, parallel_label, a_key in (
                ("MaskNet_AT_P", "Parallel_AT_P", "A_T"),
                ("MaskNet_A_P", "Parallel_A_P", "A")):
            y = variants[label]["waveform"]
            y_par = variants[parallel_label]["waveform"]
            diff = y - y_par
            res_par = y_par - x
            score_y = common.score(models, y)
            score_par = common.score(models, y_par)
            q_y = common.quality(x, y)
            q_par = common.quality(x, y_par)
            mask = variants[label]["diagnostics"]
            base[label] = {
                "parallel_reference": parallel_label,
                "mask_channel_A": mask["channel_A"],
                "mask_channel_P": mask["channel_P"],
                "mask_sum_mean": mask["sum_mean"],
                "difference_power_db_vs_parallel_residual": float(
                    10 * torch.log10(diff.square().mean().clamp_min(1e-30)
                                     / res_par.square().mean().clamp_min(1e-30))),
                "snr_delta_db_vs_parallel": q_y["snr_db"] - q_par["snr_db"],
                "score_delta_vs_parallel": {
                    "A": score_y["A"] - score_par["A"],
                    "A_T": score_y["A_T"] - score_par["A_T"],
                    "P": score_y["P"] - score_par["P"],
                },
                "quality": {k: q_y.get(k) for k in ("snr_db", "pesq_wb", "stoi")},
                "parallel_quality": {k: q_par.get(k) for k in ("snr_db", "pesq_wb", "stoi")},
            }
        rows.append(base)
    return rows


def main() -> int:
    manifest = json.loads((REPO / "data/bench/manifest.json").read_text())
    sample_ids = manifest["smoke_ids"][:3]
    static = static_checks()
    models = common.load_models()
    dynamic = mask_dynamic(models, sample_ids)
    verdict = {
        "A": "official AudioSeal base generator + base detector; paper-aligned single system",
        "A_T": "released step-600 adapted generator/detector (historical constrain/cap); "
               "paper's tokenizer-adapted system, not the paper's primary A",
        "P": "PerTh generator/decoder confidence; no independent PerTh detector; "
             "cross-responds to AudioSeal residuals",
        "Parallel_A_P": "direct A+P addition, alpha=1; paper Eq.1 baseline",
        "Parallel_AT_P": "direct A_T+P addition; diagnostic only",
        "PA_TFM": "independent implementation of Eq.4 structure with 8+ self-chosen constants; "
                  "not the paper's PA-TFM numbers",
        "MaskNet_A_P": "NOT AVAILABLE: no paper MaskNet(A,P) weights or training code",
        "MaskNet_AT_P": "historical v0.2.0-latent600 router; not paper-validated weights; "
                        "on real clips masks saturate near 1 and output is near-identical to Parallel",
    }
    evidence = {
        "schema": "a045.method_identity.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "static": static,
        "dynamic_mask_checks": dynamic,
        "verdict": verdict,
        "smoke_sample_ids": sample_ids,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(evidence, indent=2, ensure_ascii=False))
    print(json.dumps({
        "out": str(OUT),
        "samples": len(dynamic),
        "mask_means": [
            {"sample": r["sample"],
             "AT_A": r["MaskNet_AT_P"]["mask_channel_A"]["mean"],
             "AT_P": r["MaskNet_AT_P"]["mask_channel_P"]["mean"],
             "A_A": r["MaskNet_A_P"]["mask_channel_A"]["mean"],
             "A_P": r["MaskNet_A_P"]["mask_channel_P"]["mean"]}
            for r in dynamic],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())