"""Phase 1b targeted diagnosis and repair runner for the independent MaskNet(A,P).

Frozen inputs:
  * Phase 0/1 code and evidence remain untouched; the latter is hash-verified.
  * Only the 4 fixed training clips and the 40-clip validation split are loaded.
  * No test/calibration audio, no official-weight updates, no author checkpoint.

Outputs: gradient diagnostics, fixed-coefficient scan, five 300-step variants,
baseline comparison, S1-S6 screening and a Phase 2 split review.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO), str(REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bench.common import MESSAGE, load_models, message_tensor, sha256_file  # noqa: E402
from bench.train_masknet_phase01 import (  # noqa: E402
    load_batch, save_checkpoint,
)
from masknet_ap.data import build_split, verify_split_file  # noqa: E402
from masknet_ap.losses import add_gaussian_noise  # noqa: E402
from masknet_ap.model import MaskNetAP, RouterConfig  # noqa: E402
from masknet_ap.phase1b import (  # noqa: E402
    build_terms, compose_phase1b, fixed_mask_scan, gradient_diagnostics,
    make_baseline_candidates, make_learned_candidates, make_router_phase1b,
    paired_deltas, summarize_degeneration,
)
from masknet_ap.runtime import (  # noqa: E402
    bit_accuracy, freeze_module, mask_stats, module_state_hash,
    paired_bootstrap_ci, score_candidate, snr_db,
    speaker_cluster_bootstrap_ci,
)

SR = 16000
PHASE01_DIR = REPO / "evidence/bench/masknet_phase01"
ARCHIVE_DIR = REPO / "evidence/bench/masknet_phase1b/archive"

SCREEN_FLAGS = (
    "A_all_zero", "A_all_one", "P_all_zero", "P_all_one",
    "single_channel_suppressed", "channels_identical",
)
METRIC_KEYS = (
    "A_presence", "A_presence_p10", "A_presence_p90", "A_bit_acc",
    "P_confidence_internal_raw", "P_confidence_internal",
    "P_confidence_public", "snr_db", "pesq_wb", "stoi",
    "clip_fraction_pre", "clip_fraction_after",
)
MARGIN_MAP = {
    "A_presence": "A_presence_mean_delta_min",
    "P_confidence_public": "P_confidence_mean_delta_min",
    "A_bit_acc": "A_bit_acc_delta_min",
    "snr_db": "snr_gain_db_min",
    "pesq_wb": "pesq_delta_min",
    "stoi": "stoi_delta_min",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def json_dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def logit(value: float) -> float:
    clamped = min(max(float(value), 1e-6), 1.0 - 1e-6)
    return math.log(clamped / (1.0 - clamped))


def verify_archive() -> dict:
    manifest = ARCHIVE_DIR / "phase01_files.sha256"
    mismatches = []
    checked = 0
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        path = REPO / relative
        actual = sha256_file(path) if path.exists() else None
        checked += 1
        if actual != expected:
            mismatches.append({"path": relative, "expected": expected, "actual": actual})
    return {
        "manifest": str(manifest.relative_to(REPO)),
        "tarball": str((ARCHIVE_DIR / "phase01_evidence.tar.gz").relative_to(REPO)),
        "tarball_sha256": sha256_file(ARCHIVE_DIR / "phase01_evidence.tar.gz"),
        "files_checked": checked,
        "mismatches": mismatches,
        "passed": not mismatches and checked > 0,
    }


def load_stage11_router(path: Path, router_config: dict) -> tuple[MaskNetAP, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    router = MaskNetAP(RouterConfig(**router_config))
    router.load_state_dict(payload["router_state"])
    router.eval()
    return router, {
        "path": str(path.relative_to(REPO)),
        "file_sha256": sha256_file(path),
        "state_sha256": module_state_hash(router),
        "checkpoint_step": int(payload.get("step", -1)),
    }


def batch_forward_stats(router: MaskNetAP, x: torch.Tensor) -> dict:
    router.eval()
    with torch.no_grad():
        return mask_stats(router(x))


def make_variant_router(variant: dict, scan_point: dict, router_config: dict,
                        seed: int) -> MaskNetAP:
    init = variant["init"]
    bias = None
    if init.get("from_scan"):
        bias = (logit(scan_point["alpha"]), logit(scan_point["beta"]))
    return make_router_phase1b(
        router_config, seed,
        final_weight_scale=float(init.get("final_weight_scale", 1.0)),
        final_bias=bias,
    )


def train_variant(models, router: MaskNetAP, batch: dict, message: torch.Tensor,
                  variant: dict, config: dict, det_norm: dict | None,
                  outdir: Path, deadline: float, frozen_param_ids: set[int]) -> dict:
    train_cfg = config["base_training"]
    steps = int(train_cfg["steps"])
    loss_cfg = variant["loss"]
    opt_cfg = variant["optimizer"]
    x = batch["x"]
    params = [p for p in router.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=float(opt_cfg["learning_rate"]),
                      weight_decay=float(train_cfg["weight_decay"]))
    optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    router_ids = {id(p) for p in params}
    only_router = optimizer_ids == router_ids
    overlaps_frozen = bool(optimizer_ids & frozen_param_ids)
    if not only_router or overlaps_frozen:
        raise RuntimeError(
            f"optimizer audit failed: only_router={only_router}, "
            f"overlaps_frozen={overlaps_frozen}"
        )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=float(opt_cfg["eta_min"])
    )
    noise_gen = torch.Generator().manual_seed(int(train_cfg["noise_seed"]))
    log_path = outdir / "train_log.csv"
    fieldnames = [
        "step", "elapsed_sec", "lr", "loss_total", "loss_A", "loss_P",
        "loss_wav_norm", "loss_wav_raw", "loss_quiet", "loss_reg", "loss_min",
        "weighted_A", "weighted_P", "weighted_wav", "weighted_quiet",
        "weighted_reg", "weighted_min",
        "grad_norm_total", "grad_norm_final_A", "grad_norm_final_P",
        "mask_A_mean", "mask_A_std", "mask_A_min", "mask_A_max",
        "mask_P_mean", "mask_P_std", "mask_P_min", "mask_P_max",
        "mask_corr_AP", "snr_db", "clip_fraction_pre", "clip_fraction_after",
        "noise_scale_mean", "A_presence", "A_bit_acc",
        "P_confidence_raw", "P_confidence_clipped",
    ]
    started = time.perf_counter()
    rows: list[dict] = []
    failure = None
    stopped_by_budget = False
    router.train()
    with log_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for step in range(steps):
            if time.perf_counter() > deadline:
                stopped_by_budget = True
                break
            built = build_terms(
                models, router, batch, message, loss_cfg,
                float(train_cfg["snr_db"]), noise_gen,
            )
            terms = built["terms"]
            total, weighted = compose_phase1b(terms, loss_cfg, det_norm)
            if not bool(torch.isfinite(total)):
                failure = f"non-finite total loss at step {step}"
                break
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            grads = [p.grad for p in params]
            grad_norm_total = float(torch.sqrt(sum(
                (g.square().sum() if g is not None else torch.tensor(0.0))
                for g in grads
            )))
            if not math.isfinite(grad_norm_total):
                failure = f"non-finite gradient norm at step {step}"
                break
            if step >= 20 and grad_norm_total == 0.0:
                failure = f"zero gradient norm at step {step}"
                break
            final_grad = router.out.weight.grad
            channel_grads = {
                "A": None if final_grad is None else float(torch.sqrt(final_grad[0].square().sum())),
                "P": None if final_grad is None else float(torch.sqrt(final_grad[1].square().sum())),
            }
            mstats = mask_stats(built["masks"])
            row = {
                "step": step,
                "elapsed_sec": round(time.perf_counter() - started, 4),
                "lr": optimizer.param_groups[0]["lr"],
                "loss_total": float(total.detach()),
                "loss_A": float(terms["A"].detach()),
                "loss_P": float(terms["P"].detach()),
                "loss_wav_norm": float(terms["wav"].detach()),
                "loss_wav_raw": float(terms["wav_raw"].detach()),
                "loss_quiet": float(terms["quiet"].detach()),
                "loss_reg": float(terms["reg"].detach()),
                "loss_min": float(terms["min"].detach()),
                "weighted_A": float(weighted["A"].detach()),
                "weighted_P": float(weighted["P"].detach()),
                "weighted_wav": float(weighted["wav"].detach()),
                "weighted_quiet": float(weighted["quiet"].detach()),
                "weighted_reg": float(weighted["reg"].detach()),
                "weighted_min": float(weighted["min"].detach()),
                "grad_norm_total": grad_norm_total,
                "grad_norm_final_A": channel_grads["A"],
                "grad_norm_final_P": channel_grads["P"],
                "mask_A_mean": mstats["A"]["mean"],
                "mask_A_std": mstats["A"]["std"],
                "mask_A_min": mstats["A"]["min"],
                "mask_A_max": mstats["A"]["max"],
                "mask_P_mean": mstats["P"]["mean"],
                "mask_P_std": mstats["P"]["std"],
                "mask_P_min": mstats["P"]["min"],
                "mask_P_max": mstats["P"]["max"],
                "mask_corr_AP": mstats["A_vs_P"]["corr_mean"],
                "snr_db": snr_db(x, built["y"]),
                "clip_fraction_pre": float((built["pre_clip"].abs() > 1.0).float().mean()),
                "clip_fraction_after": float((built["y"].abs() > 1.0).float().mean()),
                "noise_scale_mean": None,
                "A_presence": float(built["p_a"].mean().detach()),
                "A_bit_acc": bit_accuracy(built["bits"], message),
                "P_confidence_raw": float(built["c_p"].mean().detach()),
                "P_confidence_clipped": float(built["c_p"].clamp(0, 1).mean().detach()),
            }
            writer.writerow(row)
            handle.flush()
            rows.append(row)
            if step % int(train_cfg["checkpoint_every"]) == 0:
                save_checkpoint(
                    outdir / "checkpoints" / f"router_step_{step:04d}.pt",
                    router, optimizer, step, config,
                    f"Phase 1b variant {variant['name']}",
                )
            torch.nn.utils.clip_grad_norm_(params, float(train_cfg["grad_clip"]))
            optimizer.step()
            scheduler.step()
    elapsed = time.perf_counter() - started
    last = rows[-1] if rows else None
    return {
        "steps_completed": len(rows),
        "requested_steps": steps,
        "elapsed_sec": round(elapsed, 3),
        "stopped_by_budget": bool(stopped_by_budget),
        "failure": failure,
        "last_row": last,
        "optimizer_parameter_tensor_count": len(params),
        "optimizer_parameter_element_count": int(sum(p.numel() for p in params)),
        "optimizer_parameters_only_router": bool(only_router),
        "optimizer_overlaps_frozen": bool(overlaps_frozen),
    }


def score_batch(models, items: list[dict], message: torch.Tensor, noise_seed: int,
                set_name: str, variant: str | None, candidates_for) -> list[dict]:
    records = []
    for index, item in enumerate(items):
        x, da, dp, record = item["x"], item["da"], item["dp"], item["record"]
        candidates = candidates_for(x, da, dp, index)
        item_noise_seed = int(noise_seed) + int(record["speaker_id"]) + index
        for candidate, payload in candidates.items():
            y, masks, pre_clip_fraction = payload
            for condition in ("clean", "GN20"):
                y_eval = y
                if condition == "GN20":
                    y_eval, _ = add_gaussian_noise(
                        y, 20.0,
                        generator=torch.Generator().manual_seed(item_noise_seed),
                    )
                metrics = score_candidate(
                    models, x, y_eval, message,
                    include_quality=(condition == "clean" and candidate != "clean"),
                    pre_clip_fraction=pre_clip_fraction,
                )
                records.append({
                    "set": set_name,
                    "variant": variant,
                    "candidate": candidate,
                    "condition": condition,
                    "sample_id": record["id"],
                    "speaker_id": int(record["speaker_id"]),
                    "mask_stats": (mask_stats(masks) if masks is not None else None),
                    **metrics,
                })
    return records


def summarize_records(records: list[dict], condition: str) -> dict:
    summary = {}
    subset_condition = [r for r in records if r["condition"] == condition]
    for candidate in sorted({r["candidate"] for r in subset_condition}):
        rows = [r for r in subset_condition if r["candidate"] == candidate]
        entry = {}
        for key in METRIC_KEYS:
            values = [r[key] for r in rows if r.get(key) is not None]
            if values:
                entry[key] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "n": len(values),
                }
        exact = [r["A_bits_exact"] for r in rows if "A_bits_exact" in r]
        if exact:
            entry["A_bits_exact_rate"] = {
                "mean": float(np.mean(exact)), "std": float(np.std(exact)), "n": len(exact),
            }
        summary[candidate] = entry
    return summary


def index_by_sample(records: list[dict], condition: str) -> dict:
    by_id = {}
    for row in records:
        if row["condition"] != condition:
            continue
        by_id.setdefault(row["sample_id"], {})[row["candidate"]] = row
    return by_id


def variant_margins(variant_records: list[dict], baseline_records: list[dict],
                    margins: dict) -> dict:
    merged = [r for r in baseline_records if r["condition"] == "clean"]
    merged += [r for r in variant_records if r["condition"] == "clean"]
    by_id = index_by_sample(merged, "clean")
    result = {}
    for metric, margin_key in MARGIN_MAP.items():
        rows = paired_deltas(by_id, "Learned_final", "Parallel_A_P", metric)
        deltas = [row["delta"] for row in rows]
        lower = speaker_cluster_bootstrap_ci(rows, "delta")[0] if rows else None
        result[metric] = {
            "required_lower_bound": float(margins[margin_key]),
            "observed_speaker_cluster_lower_bound": lower,
            "mean_delta": float(np.mean(deltas)) if deltas else None,
            "min_delta": float(np.min(deltas)) if deltas else None,
            "max_delta": float(np.max(deltas)) if deltas else None,
            "learned_mean": float(np.mean([row["left"] for row in rows])) if rows else None,
            "parallel_mean": float(np.mean([row["right"] for row in rows])) if rows else None,
            "paired_bootstrap95": paired_bootstrap_ci(deltas),
            "speaker_cluster_bootstrap95": speaker_cluster_bootstrap_ci(rows, "delta") if rows else [None, None],
            "passed": bool(lower is not None and lower >= float(margins[margin_key])),
        }
    return result


def screen_variant(variant: dict, training: dict, train_mask_summary: dict,
                   eval_records: list[dict], margins_result: dict,
                   scan: dict, config: dict) -> dict:
    screen_cfg = config["screening"]
    val_clean = [r for r in eval_records
                 if r["condition"] == "clean" and r["candidate"] == "Learned_final"]
    val_mask_summary = summarize_degeneration(val_clean)
    s1 = bool(
        training.get("failure") is None
        and not training.get("stopped_by_budget")
        and int(training.get("steps_completed", 0)) == int(training.get("requested_steps", -1))
    )
    flags = {
        "train": {key: bool(train_mask_summary.get(key)) for key in SCREEN_FLAGS},
        "validation": {key: bool(val_mask_summary.get(key)) for key in SCREEN_FLAGS},
    }
    s2 = bool(
        not any(flags["train"].values()) and not any(flags["validation"].values())
        and train_mask_summary.get("A") is not None
        and val_mask_summary.get("n", 0) > 0
    )
    s3 = bool(
        val_mask_summary.get("n", 0) > 0
        and screen_cfg["mask_mean_min"] <= val_mask_summary["A_mean"] <= screen_cfg["mask_mean_max"]
        and screen_cfg["mask_mean_min"] <= val_mask_summary["P_mean"] <= screen_cfg["mask_mean_max"]
        and val_mask_summary["A_std_mean"] > screen_cfg["mask_std_min"]
        and val_mask_summary["P_std_mean"] > screen_cfg["mask_std_min"]
    )
    s4 = bool(margins_result and all(entry["passed"] for entry in margins_result.values()))
    last = training.get("last_row") or {}
    s5 = bool(
        last.get("grad_norm_final_A") is not None
        and last.get("grad_norm_final_P") is not None
        and last["grad_norm_final_A"] > screen_cfg["final_channel_grad_min"]
        and last["grad_norm_final_P"] > screen_cfg["final_channel_grad_min"]
    )
    candidate_p = float(np.mean([
        r["P_confidence_public"] for r in val_clean if r.get("P_confidence_public") is not None
    ])) if val_clean else None
    a_only_rows = [
        r for r in eval_records
        if r["condition"] == "clean" and r["candidate"] == "A_only"
        and r.get("P_confidence_public") is not None
    ]
    a_only_p = float(np.mean([
        r["P_confidence_public"] for r in a_only_rows
    ])) if a_only_rows else None
    scan_clean = {
        (entry["alpha"], entry["beta"]): entry
        for entry in scan["summary"] if entry["condition"] == "clean"
    }
    p_only_scan = scan_clean.get((0.0, 1.0), {}).get("P_public_mean")
    a_only_scan = scan_clean.get((1.0, 0.0), {}).get("P_public_mean")
    s6 = bool(
        candidate_p is not None and a_only_p is not None
        and candidate_p - a_only_p >= screen_cfg["p_minus_a_only_min"]
        and p_only_scan is not None and a_only_scan is not None
        and p_only_scan > a_only_scan
    )
    checks = {"S1": s1, "S2": s2, "S3": s3, "S4": s4, "S5": s5, "S6": s6}
    return {
        "variant": variant["name"],
        "origin": variant["origin"],
        "checks": checks,
        "passed": bool(all(checks.values())),
        "failed_checks": [key for key, value in checks.items() if not value],
        "S1": {
            "steps_completed": training.get("steps_completed"),
            "requested_steps": training.get("requested_steps"),
            "failure": training.get("failure"),
            "stopped_by_budget": training.get("stopped_by_budget"),
        },
        "S2": {"flags": flags, "train": train_mask_summary, "validation": val_mask_summary},
        "S3": {
            "required": {
                "mean_min": screen_cfg["mask_mean_min"],
                "mean_max": screen_cfg["mask_mean_max"],
                "std_min": screen_cfg["mask_std_min"],
            },
            "observed": {
                "A_mean": val_mask_summary.get("A_mean"),
                "P_mean": val_mask_summary.get("P_mean"),
                "A_std_mean": val_mask_summary.get("A_std_mean"),
                "P_std_mean": val_mask_summary.get("P_std_mean"),
            },
        },
        "S4": margins_result,
        "S5": {
            "required_min": screen_cfg["final_channel_grad_min"],
            "final_grad_A": last.get("grad_norm_final_A"),
            "final_grad_P": last.get("grad_norm_final_P"),
        },
        "S6": {
            "required_min_delta": screen_cfg["p_minus_a_only_min"],
            "candidate_P_public_mean": candidate_p,
            "A_only_P_public_mean": a_only_p,
            "delta": None if (candidate_p is None or a_only_p is None) else candidate_p - a_only_p,
            "scan_P_only_P_public": p_only_scan,
            "scan_A_only_P_public": a_only_scan,
            "scan_P_only_gt_A_only": bool(
                p_only_scan is not None and a_only_scan is not None and p_only_scan > a_only_scan
            ),
        },
    }


def split_review(split: dict) -> dict:
    manifest = json.loads((REPO / "data/bench/manifest.json").read_text())
    test_records = manifest["samples"]["test"] + manifest["samples"]["test_negative"]
    groups = {
        "train": split["splits"]["train"],
        "validation": split["splits"]["validation"],
        "calibration": split["splits"]["calibration"],
        "test_sealed": test_records,
    }
    speaker_sets = {name: {int(r["speaker_id"]) for r in records}
                    for name, records in groups.items()}
    id_sets = {name: {r["id"] for r in records} for name, records in groups.items()}
    hash_sets = {name: {r["wav_sha256"] for r in records} for name, records in groups.items()}
    names = list(groups)
    overlaps = {}
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlaps[f"{left}_vs_{right}"] = {
                "speaker_ids": sorted(speaker_sets[left] & speaker_sets[right]),
                "sample_ids": sorted(id_sets[left] & id_sets[right]),
                "wav_sha256": sorted(hash_sets[left] & hash_sets[right]),
            }
    train_hours = sum(float(r["duration_sec"]) for r in groups["train"]) / 3600.0
    train_minutes = train_hours * 60.0
    return {
        "schema": "a045.masknet_ap.phase1b.split_review.v1",
        "generated_at": utc_now(),
        "counts": split["counts"],
        "train_total_audio_hours": train_hours,
        "train_total_audio_minutes": train_minutes,
        "phase1b_training_clips": len(split["phase1_batch"]),
        "phase1b_training_crop_seconds": 4.0,
        "validation_clips": len(groups["validation"]),
        "calibration_clips": len(groups["calibration"]),
        "test_positive_clips_sealed": len(manifest["samples"]["test"]),
        "test_negative_clips_sealed": len(manifest["samples"]["test_negative"]),
        "pairwise_overlaps": overlaps,
        "four_way_disjoint": bool(all(
            not entry["speaker_ids"] and not entry["sample_ids"] and not entry["wav_sha256"]
            for entry in overlaps.values()
        )),
        "calibration_reused_for_training_or_validation": False,
        "test_audio_loaded": False,
        "paper_scale_reference": (
            "LibriSpeech train-clean-100 is commonly described as 251 speakers and "
            "about 100 hours; it is not present locally and was not downloaded."
        ),
        "conclusion": (
            "The local 20-speaker / 200-clip (~{:.1f} min) train split is far below "
            "paper-scale Phase 2 training. Phase 2 is not feasible with the current "
            "data; adding train-clean-100 requires explicit approval."
        ).format(train_minutes),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="masknet_ap/configs/phase01b.json")
    parser.add_argument("--outdir", default="evidence/bench/masknet_phase1b")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--budget-seconds", type=float, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--variant-limit", type=int, default=None)
    parser.add_argument("--validation-limit", type=int, default=None)
    args = parser.parse_args()

    config = json.loads((REPO / args.config).read_text())
    if args.steps is not None:
        config["base_training"]["steps"] = int(args.steps)
    if args.budget_seconds is not None:
        config["budget_sec"] = float(args.budget_seconds)
    if args.smoke:
        config["base_training"]["steps"] = min(int(config["base_training"]["steps"]), 2)
        config["scan"]["levels"] = [0.0, 0.5, 1.0]
        config["budget_sec"] = float(args.budget_seconds or 900.0)
    torch.set_num_threads(int(config["base_training"]["threads"]))
    outdir = REPO / args.outdir
    allowed_existing = {"archive"}
    if outdir.exists():
        extra = {p.name for p in outdir.iterdir()} - allowed_existing
        if extra:
            raise SystemExit(f"refusing to overwrite non-empty outdir: {outdir} ({sorted(extra)})")
    outdir.mkdir(parents=True, exist_ok=True)
    for sub in ("stage11_diagnostics", "baselines", "variants"):
        (outdir / sub).mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    deadline = started + float(config["budget_sec"]) - 120.0

    archive = verify_archive()
    if not archive["passed"]:
        raise SystemExit(f"Phase 0/1 archive verification failed: {archive['mismatches'][:3]}")
    json_dump(outdir / "archive_verification.json", archive)

    split = build_split()
    phase01_split = PHASE01_DIR / "split.json"
    if phase01_split.exists():
        verify_split_file(phase01_split, split)
    split_path = outdir / "split.json"
    if split_path.exists():
        verify_split_file(split_path, split)
    else:
        json_dump(split_path, split)
    json_dump(outdir / "config_resolved.json", config)
    (outdir / "command.txt").write_text(" ".join([sys.executable, *sys.argv]) + "\n")

    message = message_tensor(MESSAGE)
    models = load_models(load_mask=False, threads=int(config["base_training"]["threads"]))
    frozen_modules = {
        "audioseal_generator": models.base_gen,
        "audioseal_detector": models.base_det,
        "perth_net": models.perth.perth_net,
    }
    frozen_before = {
        name: freeze_module(module) for name, module in frozen_modules.items()
    }
    frozen_param_ids = {
        id(parameter)
        for module in frozen_modules.values()
        for parameter in module.parameters()
    }
    frozen_parameter_count = sum(
        parameter.numel()
        for module in frozen_modules.values()
        for parameter in module.parameters()
    )

    train_batch = load_batch(
        models, split["phase1_batch"], float(config["base_training"]["crop_seconds"]),
        message,
    )
    val_records = split["phase1_validation"]
    if args.validation_limit is not None:
        val_records = val_records[:int(args.validation_limit)]
    val_batch = load_batch(
        models, val_records, float(config["base_training"]["crop_seconds"]), message
    )
    val_items = [
        {
            "x": val_batch["x"][i:i + 1],
            "da": val_batch["da"][i:i + 1],
            "dp": val_batch["dp"][i:i + 1],
            "record": val_batch["records"][i],
        }
        for i in range(len(val_batch["records"]))
    ]

    stage11_init, stage11_init_meta = load_stage11_router(
        PHASE01_DIR / "checkpoints/router_init.pt", config["router"]
    )
    stage11_final, stage11_final_meta = load_stage11_router(
        PHASE01_DIR / "checkpoints/router_final.pt", config["router"]
    )
    variants = list(config["variants"])
    if args.variant_limit is not None:
        variants = variants[:int(args.variant_limit)]
    control_loss = config["variants"][0]["loss"]
    noise_seed = int(config["base_training"]["noise_seed"])
    snr_training = float(config["base_training"]["snr_db"])

    print("[phase1b] stage-11 gradient diagnostics", flush=True)
    stage11_diag_init = gradient_diagnostics(
        models, stage11_init, train_batch, message, control_loss, None,
        snr_training, noise_seed, "stage11_init",
    )
    stage11_diag_final = gradient_diagnostics(
        models, stage11_final, train_batch, message, control_loss, None,
        snr_training, noise_seed, "stage11_final",
    )
    for name, diag, router in (
        ("init", stage11_diag_init, stage11_init),
        ("final", stage11_diag_final, stage11_final),
    ):
        diag["train_mask_stats"] = batch_forward_stats(router, train_batch["x"])
        diag["router_state_sha256"] = module_state_hash(router)
        json_dump(outdir / "stage11_diagnostics" / f"{name}.json", diag)
    det_norm = {
        "A": float(stage11_diag_init["loss_values"]["A"]),
        "P": float(stage11_diag_init["loss_values"]["P"]),
    }
    if det_norm["A"] <= 1e-8 or det_norm["P"] <= 1e-8:
        raise RuntimeError(f"invalid detection normalization constants: {det_norm}")

    print("[phase1b] fixed-coefficient scan", flush=True)
    scan_started = time.perf_counter()
    scan = fixed_mask_scan(
        models, train_batch, message,
        [float(v) for v in config["scan"]["levels"]],
        list(config["scan"]["conditions"]),
        noise_seed, snr_training,
    )
    scan["elapsed_sec"] = round(time.perf_counter() - scan_started, 3)
    scan["normalization_constants"] = det_norm
    json_dump(outdir / "scan.json", scan)
    with (outdir / "scan.csv").open("w", newline="") as handle:
        fields = ["alpha", "beta", "condition", "A_presence_mean", "A_bit_acc_mean",
                  "P_public_mean", "snr_db_mean", "n"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for entry in scan["summary"]:
            writer.writerow(entry)
    scan_point = scan["selected_point"]
    scan_point_tuple = (float(scan_point["alpha"]), float(scan_point["beta"]))
    print(f"[phase1b] scan selected point {scan_point_tuple} ({scan['selected_reason']})", flush=True)

    print("[phase1b] baseline evaluation", flush=True)
    baseline_started = time.perf_counter()
    baseline_records = score_batch(
        models, val_items, message, noise_seed, "validation", None,
        lambda x, da, dp, index: make_baseline_candidates(x, da, dp, scan_point_tuple),
    )
    json_dump(outdir / "baselines" / "eval_records.json", {
        "schema": "a045.masknet_ap.phase1b.eval_records.v1",
        "generated_at": utc_now(),
        "set": "validation",
        "variant": None,
        "records": baseline_records,
    })
    baseline_summary = summarize_records(baseline_records, "clean")
    baseline_summary_gn20 = summarize_records(baseline_records, "GN20")
    json_dump(outdir / "baselines" / "eval_summary.json", {
        "schema": "a045.masknet_ap.phase1b.eval_summary.v1",
        "generated_at": utc_now(),
        "scan_point": scan_point,
        "clean": baseline_summary,
        "GN20": baseline_summary_gn20,
    })
    baseline_elapsed = time.perf_counter() - baseline_started

    variant_results = {}
    any_budget_skip = False
    per_variant_elapsed: list[float] = []
    for variant in variants:
        name = variant["name"]
        elapsed_so_far = time.perf_counter() - started
        estimate = max(300.0, 1.1 * max(per_variant_elapsed, default=0.0))
        if elapsed_so_far + estimate > float(config["budget_sec"]) - 60.0:
            any_budget_skip = True
            variant_results[name] = {
                "variant": name,
                "origin": variant["origin"],
                "skipped": True,
                "reason": "budget_exhausted_before_start",
                "passed": False,
            }
            json_dump(outdir / "variants" / name / "screening.json", variant_results[name])
            print(f"[phase1b] skipped {name}: budget", flush=True)
            continue
        variant_started = time.perf_counter()
        variant_dir = outdir / "variants" / name
        variant_dir.mkdir(parents=True, exist_ok=True)
        print(f"[phase1b] variant {name} init", flush=True)
        router = make_variant_router(
            variant, scan_point, config["router"], int(config["base_training"]["seed"])
        )
        init_stats = batch_forward_stats(router, train_batch["x"])
        diagnostics_init = gradient_diagnostics(
            models, router, train_batch, message, variant["loss"],
            det_norm if variant["loss"].get("normalize_detection") else None,
            snr_training, noise_seed, f"{name}_init",
        )
        diagnostics_init["train_mask_stats"] = init_stats
        diagnostics_init["router_state_sha256"] = module_state_hash(router)
        json_dump(variant_dir / "diagnostics_init.json", diagnostics_init)
        save_checkpoint(
            variant_dir / "checkpoints" / "router_init.pt", router, None, 0,
            config, f"Phase 1b variant {name} init",
        )
        training = train_variant(
            models, router, train_batch, message, variant, config,
            det_norm if variant["loss"].get("normalize_detection") else None,
            variant_dir, deadline, frozen_param_ids,
        )
        save_checkpoint(
            variant_dir / "checkpoints" / "router_final.pt", router, None,
            training["steps_completed"], config, f"Phase 1b variant {name} final",
        )
        train_mask_summary = batch_forward_stats(router, train_batch["x"])
        diagnostics_final = gradient_diagnostics(
            models, router, train_batch, message, variant["loss"],
            det_norm if variant["loss"].get("normalize_detection") else None,
            snr_training, noise_seed, f"{name}_final",
        )
        diagnostics_final["train_mask_stats"] = train_mask_summary
        diagnostics_final["router_state_sha256"] = module_state_hash(router)
        json_dump(variant_dir / "diagnostics_final.json", diagnostics_final)

        print(f"[phase1b] variant {name} evaluation", flush=True)
        init_router = make_variant_router(
            variant, scan_point, config["router"], int(config["base_training"]["seed"])
        )
        init_router.load_state_dict(torch.load(
            variant_dir / "checkpoints" / "router_init.pt",
            map_location="cpu", weights_only=True,
        )["router_state"])
        init_router.eval()
        router.eval()
        variant_eval_config = dict(config)

        def learned_candidates(x, da, dp, index, _init=init_router, _final=router):
            with torch.no_grad():
                _init.eval()
                _final.eval()
                masks_init = _init(x)
                masks_final = _final(x)
            return make_learned_candidates(x, da, dp, masks_init, masks_final)

        learned_records = score_batch(
            models, val_items, message, noise_seed, "validation", name,
            learned_candidates,
        )
        histograms = {}
        for candidate, sub_router in (("Learned_init", init_router), ("Learned_final", router)):
            counts = {"A": np.zeros(40), "P": np.zeros(40), "n": 0}
            with torch.no_grad():
                for item in val_items:
                    array = sub_router(item["x"])[0].cpu().numpy()
                    for channel, channel_name in enumerate(("A", "P")):
                        values, _ = np.histogram(array[channel], bins=40, range=(0.0, 1.0))
                        counts[channel_name] += values
                    counts["n"] += array.shape[1]
            histograms[candidate] = {
                "n_samples": int(counts["n"]),
                "A": (counts["A"] / max(1, counts["n"])).tolist(),
                "P": (counts["P"] / max(1, counts["n"])).tolist(),
            }
        json_dump(variant_dir / "eval_records.json", {
            "schema": "a045.masknet_ap.phase1b.eval_records.v1",
            "generated_at": utc_now(),
            "set": "validation",
            "variant": name,
            "records": learned_records,
        })
        margins_result = variant_margins(
            learned_records, baseline_records, config["validation_margins"]
        )
        val_mask_summary = summarize_degeneration([
            r for r in learned_records
            if r["condition"] == "clean" and r["candidate"] == "Learned_final"
        ])
        variant_summary = {
            "schema": "a045.masknet_ap.phase1b.eval_summary.v1",
            "generated_at": utc_now(),
            "variant": name,
            "origin": variant["origin"],
            "description": variant["description"],
            "init_mask_stats_train": init_stats,
            "final_mask_stats_train": train_mask_summary,
            "final_mask_degeneration_train": summarize_degeneration(
                [{"mask_stats": train_mask_summary}]
            ),
            "final_mask_degeneration_validation": val_mask_summary,
            "clean": summarize_records(learned_records, "clean"),
            "GN20": summarize_records(learned_records, "GN20"),
            "margins_vs_parallel": margins_result,
            "mask_histograms": {"bins": {"edges": np.linspace(0.0, 1.0, 41).tolist()},
                                "candidates": histograms},
            "training": training,
            "diagnostics_init_summary": {
                "detection_final_channel_norm_ratio_P_over_A":
                    diagnostics_init["detection_final_channel_norm_ratio_P_over_A"],
                "cosine_trunk_weighted": diagnostics_init["cosine_trunk_weighted"],
            },
            "diagnostics_final_summary": {
                "detection_final_channel_norm_ratio_P_over_A":
                    diagnostics_final["detection_final_channel_norm_ratio_P_over_A"],
                "cosine_trunk_weighted": diagnostics_final["cosine_trunk_weighted"],
            },
        }
        json_dump(variant_dir / "eval_summary.json", variant_summary)
        screening = screen_variant(
            variant, training, train_mask_summary,
            baseline_records + learned_records, margins_result, scan, config,
        )
        json_dump(variant_dir / "screening.json", screening)
        variant_elapsed = time.perf_counter() - variant_started
        per_variant_elapsed.append(variant_elapsed)
        train_degeneration = summarize_degeneration(
            [{"mask_stats": train_mask_summary}]
        )
        variant_results[name] = {
            "variant": name,
            "origin": variant["origin"],
            "skipped": False,
            "elapsed_sec": round(variant_elapsed, 3),
            "passed": screening["passed"],
            "failed_checks": screening["failed_checks"],
            "screening": screening,
            "training": {
                "steps_completed": training["steps_completed"],
                "failure": training["failure"],
                "elapsed_sec": training["elapsed_sec"],
            },
            "mask_degeneration_train": train_degeneration,
            "mask_degeneration_validation": val_mask_summary,
            "A_mean": val_mask_summary.get("A_mean"),
            "P_mean": val_mask_summary.get("P_mean"),
            "A_std_mean": val_mask_summary.get("A_std_mean"),
            "P_std_mean": val_mask_summary.get("P_std_mean"),
            "router_state_sha256": module_state_hash(router),
            "init_mask_stats_train": init_stats,
        }
        json_dump(outdir / "variants" / name / "result.json", variant_results[name])
        print(
            f"[phase1b] {name}: passed={screening['passed']} "
            f"failed={screening['failed_checks']} A={val_mask_summary.get('A_mean'):.4f} "
            f"P={val_mask_summary.get('P_mean'):.4f}",
            flush=True,
        )

    frozen_after = {
        name: module_state_hash(module) for name, module in frozen_modules.items()
    }
    frozen_unchanged = frozen_after == {
        name: frozen_before[name]["state_sha256"] for name in frozen_after
    }
    if not frozen_unchanged:
        raise RuntimeError("frozen weights changed during Phase 1b")

    completed = [
        entry for entry in variant_results.values()
        if not entry.get("skipped") and entry.get("training", {}).get("failure") is None
    ]
    any_pass = any(entry.get("passed") for entry in variant_results.values())
    all_completed_and_failed = bool(
        len(completed) == len(variant_results) and completed
        and all(not entry["passed"] for entry in completed)
    )
    if args.smoke:
        decision = "SMOKE_COMPLETED_NOT_A_RESULT"
        status = "SMOKE_COMPLETED"
    elif any_pass:
        decision = "PHASE1B_SCREEN_PASS_WAIT_APPROVAL"
        status = "PHASE1B_SCREEN_PASS_WAIT_APPROVAL"
    elif all_completed_and_failed and not any_budget_skip:
        decision = "PHASE1B_NEGATIVE_STOP_MASKNET_TRAINING_RESEARCH"
        status = "PHASE1B_NEGATIVE_STOP"
    else:
        decision = "PHASE1B_INCOMPLETE_BUDGET_OR_FAILURE"
        status = "PHASE1B_INCOMPLETE"

    screening_summary = {
        "schema": "a045.masknet_ap.phase1b.screening.v1",
        "generated_at": utc_now(),
        "smoke": bool(args.smoke),
        "variants": variant_results,
        "any_pass": bool(any_pass),
        "all_completed_and_failed": bool(all_completed_and_failed),
        "budget_exhausted": bool(any_budget_skip),
        "decision": decision,
        "margins": config["validation_margins"],
        "screening": config["screening"],
    }
    json_dump(outdir / "screening.json", screening_summary)
    lines = ["# Phase 1b screening", "", f"Decision: `{decision}`", ""]
    lines.append("| Variant | S1 | S2 | S3 | S4 | S5 | S6 | Pass |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name, entry in variant_results.items():
        if entry.get("skipped"):
            lines.append(f"| {name} | skip | skip | skip | skip | skip | skip | no |")
            continue
        checks = entry["screening"]["checks"]
        row = " | ".join("pass" if checks[key] else "fail" for key in
                         ("S1", "S2", "S3", "S4", "S5", "S6"))
        lines.append(f"| {name} | {row} | {'yes' if entry['passed'] else 'no'} |")
    (outdir / "screening.md").write_text("\n".join(lines) + "\n")

    review = split_review(split)
    json_dump(outdir / "split_review.json", review)

    run_meta = {
        "schema": "a045.masknet_ap.phase1b.run_meta.v1",
        "generated_at": utc_now(),
        "status": status,
        "decision": decision,
        "smoke": bool(args.smoke),
        "identity": config["identity"],
        "protocol": config["protocol"],
        "config_path": args.config,
        "config_sha256": sha256_file(outdir / "config_resolved.json"),
        "split_sha256": sha256_file(split_path),
        "manifest_sha256": sha256_file(REPO / "data/bench/manifest.json"),
        "command": (outdir / "command.txt").read_text().strip(),
        "archive_verification": archive,
        "weights": {
            "audioseal_generator": sha256_file(REPO / "weights/converted/generator_base.restricted.pt"),
            "audioseal_detector": sha256_file(REPO / "weights/converted/detector_base.restricted.pt"),
            "perth_state_sha256": frozen_before["perth_net"]["state_sha256"],
        },
        "stage11_routers": {
            "init": stage11_init_meta,
            "final": stage11_final_meta,
        },
        "stage11_router_state_hashes": {
            "init": module_state_hash(stage11_init),
            "final": module_state_hash(stage11_final),
        },
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "threads": int(config["base_training"]["threads"]),
            "cpu_count": torch.get_num_threads(),
        },
        "frozen_before": frozen_before,
        "frozen_after": frozen_after,
        "frozen_unchanged": bool(frozen_unchanged),
        "frozen_parameter_count": frozen_parameter_count,
        "detection_normalization_constants": det_norm,
        "scan": {
            "selected_point": scan_point,
            "selected_reason": scan["selected_reason"],
            "feasibility_bounds": scan["feasibility_bounds"],
            "n_feasible_points": len(scan["feasible_points"]),
            "parallel_reference": scan["parallel_reference"],
            "elapsed_sec": scan["elapsed_sec"],
        },
        "baseline_eval_elapsed_sec": round(baseline_elapsed, 3),
        "validation_records": len(val_items),
        "variant_results": variant_results,
        "any_pass": bool(any_pass),
        "budget_sec": float(config["budget_sec"]),
        "total_elapsed_sec": round(time.perf_counter() - started, 3),
        "wall_clock_under_budget": bool(
            time.perf_counter() - started <= float(config["budget_sec"])
        ),
        "peak_rss_mb": round(rss_mb(), 1),
        "test_used": False,
        "test_loaded": False,
        "calibration_used": False,
        "official_weights_modified": False,
        "authors_masknet_used": False,
    }
    json_dump(outdir / "run_meta.json", run_meta)
    print(json.dumps({
        "status": status,
        "decision": decision,
        "scan_point": scan_point,
        "scan_reason": scan["selected_reason"],
        "variants": {
            name: {
                "passed": entry.get("passed"),
                "failed": entry.get("failed_checks"),
                "skipped": entry.get("skipped", False),
            }
            for name, entry in variant_results.items()
        },
        "total_elapsed_sec": run_meta["total_elapsed_sec"],
        "peak_rss_mb": run_meta["peak_rss_mb"],
    }, indent=2))


if __name__ == "__main__":
    main()