"""Phase 0/1 runner for the A045 independent MaskNet(A,P) reimplementation.

Phase 0: split audit, frozen-weight hashes, differentiable PerTh consistency,
         A/P gradient checks.
Phase 1: fixed-batch overfit for at most the configured CPU budget, followed by
         baseline comparison against Parallel, fixed weights and a silence gate.

No test audio is loaded.  No official weight is modified.  No author MaskNet
checkpoint is loaded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy import stats
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO), str(REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bench.common import MESSAGE, load_models, message_tensor, sha256_file  # noqa: E402
from masknet_ap.data import (  # noqa: E402
    build_split, load_wave_record, verify_split_file,
)
from masknet_ap.losses import (  # noqa: E402
    LossWeights, add_gaussian_noise, audio_presence_bce, compose_total,
    perth_confidence_loss, quiet_loss, reg_loss, waveform_mse,
)
from masknet_ap.model import MaskNetAP, RouterConfig, route  # noqa: E402
from masknet_ap.runtime import (  # noqa: E402
    audio_outputs, bit_accuracy, clip_fraction, freeze_module,
    internal_perth_confidence, librosa_decoder_confidence, mask_stats,
    module_state_hash, paired_bootstrap_ci, public_perth_confidence,
    score_candidate, snr_db, speaker_cluster_bootstrap_ci,
)

SR = 16000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def json_dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def make_router(config: dict, seed: int) -> MaskNetAP:
    torch.manual_seed(seed)
    return MaskNetAP(RouterConfig(**config))


def precompute_residuals(models, x: torch.Tensor, message: torch.Tensor
                         ) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[0] != 1:
        raise ValueError("precompute_residuals expects a single clip")
    with torch.no_grad():
        raw_a = models.base_gen.get_watermark(x, SR, message=message)
        da = (x + raw_a).clamp(-1.0, 1.0) - x
        px = np.asarray(
            models.perth.apply_watermark(x[0, 0].detach().cpu().numpy(), sample_rate=SR),
            dtype=np.float32,
        ).reshape(-1)
        n = x.shape[-1]
        px = np.pad(px[:n], (0, max(0, n - len(px))))
        dp = torch.from_numpy(px).view(1, 1, -1) - x
    return da.contiguous(), dp.contiguous()


def load_batch(models, records: list[dict], crop_seconds: float,
               message: torch.Tensor) -> dict:
    xs, das, dps = [], [], []
    for record in records:
        x = load_wave_record(record, crop_seconds=crop_seconds)
        da, dp = precompute_residuals(models, x, message)
        xs.append(x)
        das.append(da)
        dps.append(dp)
    return {
        "x": torch.cat(xs, dim=0),
        "da": torch.cat(das, dim=0),
        "dp": torch.cat(dps, dim=0),
        "records": records,
    }


def final_layer_channel_grads(router: MaskNetAP, grads: tuple[torch.Tensor | None, ...]) -> dict:
    params = list(router.parameters())
    target = router.out.weight
    for index, parameter in enumerate(params):
        if parameter is target:
            grad = grads[index]
            if grad is None:
                return {"A": None, "P": None}
            return {
                "A": float(torch.sqrt(grad[0].square().sum())),
                "P": float(torch.sqrt(grad[1].square().sum())),
            }
    raise RuntimeError("final layer weight not found in router parameters")


def _distribution(values: np.ndarray) -> dict:
    if values.size == 0:
        return {"n": 0, "mean_signed": None, "mean_abs": None,
                "max_abs": None, "p95_abs": None}
    return {
        "n": int(values.size),
        "mean_signed": float(values.mean()),
        "mean_abs": float(np.abs(values).mean()),
        "max_abs": float(np.abs(values).max()),
        "p95_abs": float(np.percentile(np.abs(values), 95)),
    }


def _correlations(left: np.ndarray, right: np.ndarray) -> tuple[float | None, float | None]:
    if left.size < 2 or np.std(left) < 1e-12 or np.std(right) < 1e-12:
        return None, None
    return (
        float(stats.pearsonr(left, right).statistic),
        float(stats.spearmanr(left, right).statistic),
    )


def historical_checkpoint_metadata(path: Path, router: MaskNetAP) -> dict:
    """Read the project's historical diagnostic checkpoint for metadata only.

    It is never loaded into the new router and never used for training.  The
    comparison is structural: parameter count and state digest.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    tensors = {name: value for name, value in state.items()
               if isinstance(value, torch.Tensor)}
    digest = hashlib.sha256()
    for name in sorted(tensors):
        value = tensors[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(value.shape)).encode("utf-8"))
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(value.numpy().tobytes())
    parameter_count = sum(value.numel() for value in tensors.values())
    return {
        "path": str(path.relative_to(REPO)),
        "file_sha256": sha256_file(path),
        "state_sha256": digest.hexdigest(),
        "parameter_count": parameter_count,
        "tensor_shapes": {name: list(value.shape) for name, value in tensors.items()},
        "role": "this project's historical diagnostic router; not an authors' checkpoint",
        "loaded_for_training": False,
        "inspected_metadata_only": True,
        "architecture_differs_from_new_router": parameter_count != router.parameter_count,
    }


def phase0_checks(models, router: MaskNetAP, train_batch: dict,
                  val_records: list[dict], config: dict, message: torch.Tensor,
                  frozen_before: dict, historical: dict) -> dict:
    router.eval()
    sample_records = train_batch["records"] + val_records[:2]
    pairs = []
    for record in sample_records:
        x = load_wave_record(record, crop_seconds=config["training"]["crop_seconds"])
        da, dp = precompute_residuals(models, x, message)
        with torch.no_grad():
            masks = router(x)
            variants = {
                "clean": x,
                "parallel": route(x, da, dp, torch.ones_like(masks)),
                "router_init": route(x, da, dp, masks),
            }
            noise_gen = torch.Generator().manual_seed(
                config["training"]["noise_seed"] + 7
            )
            variants["parallel_gn20"], _ = add_gaussian_noise(
                variants["parallel"], 20.0, generator=noise_gen
            )
            variants["router_init_gn20"], _ = add_gaussian_noise(
                variants["router_init"], 20.0, generator=noise_gen
            )
            for variant, y in variants.items():
                internal_raw = internal_perth_confidence(models.perth.perth_net, y)
                internal = float(internal_raw.clamp(0.0, 1.0).mean())
                librosa_control = float(
                    librosa_decoder_confidence(models.perth.perth_net, y)
                    .clamp(0.0, 1.0).mean()
                )
                pairs.append({
                    "sample_id": record["id"],
                    "speaker_id": record["speaker_id"],
                    "variant": variant,
                    "P_internal_raw": float(internal_raw.mean()),
                    "P_internal": internal,
                    "P_librosa_control": librosa_control,
                    "P_public": public_perth_confidence(models.perth, y),
                })

    internal = np.array([p["P_internal"] for p in pairs], dtype=float)
    librosa_control = np.array([p["P_librosa_control"] for p in pairs], dtype=float)
    public = np.array([p["P_public"] for p in pairs], dtype=float)
    torch_delta = internal - public
    librosa_delta = librosa_control - public
    resampler_delta = internal - librosa_control
    pearson_r, spearman_rho = _correlations(internal, public)
    tolerance = config["phase0_tolerances"]
    torch_dist = _distribution(torch_delta)
    librosa_dist = _distribution(librosa_delta)
    consistency_passed = bool(
        torch_dist["mean_abs"] is not None
        and torch_dist["mean_abs"] <= tolerance["internal_vs_public_mean_abs_max"]
        and torch_dist["max_abs"] <= tolerance["internal_vs_public_max_abs_max"]
        and pearson_r is not None
        and pearson_r >= tolerance["internal_vs_public_pearson_min"]
        and librosa_dist["max_abs"] is not None
        and librosa_dist["max_abs"] <= tolerance["librosa_control_vs_public_max_abs_max"]
    )
    consistency = {
        "n_pairs": len(pairs),
        "torchaudio_path_vs_public": torch_dist,
        "librosa_control_vs_public": librosa_dist,
        "resampler_only_difference": _distribution(resampler_delta),
        "pearson_r": pearson_r,
        "spearman_rho": spearman_rho,
        "pre_registered_tolerance": tolerance,
        "passed": consistency_passed,
        "pairs": pairs,
    }

    x = train_batch["x"]
    da, dp = train_batch["da"], train_batch["dp"]
    masks = router(x)
    pre_clip = x + masks[:, :1] * da + masks[:, 1:2] * dp
    y = pre_clip.clamp(-1.0, 1.0)
    y_noisy, _ = add_gaussian_noise(
        y, config["training"]["snr_db"],
        generator=torch.Generator().manual_seed(config["training"]["noise_seed"]),
    )
    p_a, bits = audio_outputs(models.base_det, y_noisy)
    loss_a = audio_presence_bce(p_a)
    c_p = internal_perth_confidence(models.perth.perth_net, y_noisy)
    loss_p = perth_confidence_loss(c_p)
    grad_a = torch.autograd.grad(loss_a, y, retain_graph=True)[0]
    grad_p = torch.autograd.grad(loss_p, y, retain_graph=True)[0]

    weights = LossWeights(**config["loss_weights"])
    loss_w_norm, loss_w_raw = waveform_mse(y, x, normalize=True)
    loss_q = quiet_loss(x, masks)
    loss_r = reg_loss(masks)
    total = compose_total(loss_a, loss_p, loss_w_norm, loss_q, loss_r, weights)
    params = tuple(router.parameters())
    grads = torch.autograd.grad(total, params, allow_unused=True)
    channel_grads = final_layer_channel_grads(router, grads)
    grad_norms = [None if g is None else float(torch.sqrt(g.square().sum())) for g in grads]
    grad_a_norm = float(torch.sqrt(grad_a.square().sum()))
    grad_p_norm = float(torch.sqrt(grad_p.square().sum()))
    router_grads_finite = all(
        value is not None and math.isfinite(value) for value in grad_norms
    )
    channel_ok = bool(
        channel_grads["A"] is not None and channel_grads["P"] is not None
        and channel_grads["A"] > 1e-8 and channel_grads["P"] > 1e-8
    )

    frozen_after = {
        name: freeze_module(module)["state_sha256"]
        for name, module in (
            ("audioseal_generator", models.base_gen),
            ("audioseal_detector", models.base_det),
            ("perth_net", models.perth.perth_net),
        )
    }
    frozen_unchanged = frozen_after == {
        name: frozen_before[name]["state_sha256"] for name in frozen_after
    }
    frozen_requires_grad_false = all(
        entry["all_requires_grad_false"] for entry in frozen_before.values()
    )
    result = {
        "schema": "a045.masknet_ap.phase0.v1",
        "generated_at": utc_now(),
        "identity": {
            "statement": config["identity"],
            "independent_reimplementation": True,
            "authors_checkpoint_loaded": False,
            "authors_official_masknet_available": False,
        },
        "router": {
            "config": config["router"],
            "parameters": router.parameter_count,
            "state_sha256": module_state_hash(router),
            "historical_checkpoint": historical,
        },
        "perth_consistency": consistency,
        "gradient_checks": {
            "A_grad_wrt_waveform_norm": grad_a_norm,
            "P_grad_wrt_waveform_norm": grad_p_norm,
            "waveform_gradients_positive": bool(
                grad_a_norm > 1e-8 and grad_p_norm > 1e-8
            ),
            "final_layer_channel_grad_norms": channel_grads,
            "both_channels_positive": channel_ok,
            "router_parameter_grad_norms": grad_norms,
            "router_parameter_grads_finite": bool(router_grads_finite),
            "A_presence": float(p_a.mean().detach()),
            "P_confidence_raw": float(c_p.mean().detach()),
            "P_confidence_clipped": float(c_p.clamp(0.0, 1.0).mean().detach()),
            "A_bit_acc": bit_accuracy(bits, message),
            "loss_A": float(loss_a.detach()),
            "loss_P": float(loss_p.detach()),
            "loss_wav_norm": float(loss_w_norm.detach()),
            "loss_wav_raw": float(loss_w_raw.detach()),
            "loss_quiet": float(loss_q.detach()),
            "loss_reg": float(loss_r.detach()),
            "loss_total": float(total.detach()),
            "pre_clip_fraction": float((pre_clip.abs() > 1.0).float().mean().detach()),
        },
        "frozen_weights": {
            "before": frozen_before,
            "after": frozen_after,
            "unchanged": bool(frozen_unchanged),
            "all_requires_grad_false": bool(frozen_requires_grad_false),
        },
        "pass": bool(
            consistency_passed and frozen_unchanged and frozen_requires_grad_false
            and grad_a_norm > 1e-8 and grad_p_norm > 1e-8 and channel_ok
            and router_grads_finite
        ),
    }
    if not result["pass"]:
        raise RuntimeError(
            "Phase 0 checks failed: "
            + json.dumps({
                "consistency": consistency["passed"],
                "frozen_unchanged": frozen_unchanged,
                "frozen_requires_grad_false": frozen_requires_grad_false,
                "A_grad": grad_a_norm,
                "P_grad": grad_p_norm,
                "channel_grads": channel_grads,
                "router_grads_finite": router_grads_finite,
            })
        )
    return result


def save_checkpoint(path: Path, router: MaskNetAP, optimizer, step: int,
                    config: dict, phase: str) -> None:
    payload = {
        "schema": "a045.masknet_ap.checkpoint.v1",
        "identity": config["identity"],
        "phase": phase,
        "step": step,
        "router_config": config["router"],
        "router_state": router.state_dict(),
        "optimizer_state": None if optimizer is None else optimizer.state_dict(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def train_router(models, router: MaskNetAP, batch: dict, message: torch.Tensor,
                 config: dict, outdir: Path, frozen_param_ids: set[int]) -> dict:
    train_cfg = config["training"]
    weights = LossWeights(**config["loss_weights"])
    x, da, dp = batch["x"], batch["da"], batch["dp"]
    params = [p for p in router.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=train_cfg["learning_rate"],
                      weight_decay=train_cfg["weight_decay"])
    optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    router_ids = {id(p) for p in params}
    optimizer_parameters_only_router = optimizer_ids == router_ids
    optimizer_overlaps_frozen = bool(optimizer_ids & frozen_param_ids)
    if not optimizer_parameters_only_router or optimizer_overlaps_frozen:
        raise RuntimeError(
            "optimizer parameter audit failed: "
            f"only_router={optimizer_parameters_only_router}, "
            f"overlaps_frozen={optimizer_overlaps_frozen}"
        )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=train_cfg["steps"], eta_min=train_cfg["eta_min"]
    )
    noise_gen = torch.Generator().manual_seed(train_cfg["noise_seed"])
    log_path = outdir / "train_log.csv"
    fieldnames = [
        "step", "elapsed_sec", "lr", "loss_total", "loss_A", "loss_P",
        "loss_wav_norm", "loss_wav_raw", "loss_quiet", "loss_reg",
        "grad_norm_total", "grad_norm_final_A", "grad_norm_final_P",
        "mask_A_mean", "mask_A_std", "mask_A_min", "mask_A_max",
        "mask_P_mean", "mask_P_std", "mask_P_min", "mask_P_max",
        "mask_corr_AP", "snr_db", "clip_fraction_pre", "clip_fraction_after",
        "noise_scale_mean", "A_presence", "A_bit_acc",
        "P_confidence_raw", "P_confidence_clipped",
    ]
    started = time.perf_counter()
    training_budget = max(60.0, train_cfg["max_seconds"] - 600.0)
    rows = []
    failure = None
    stopped_by_budget = False
    router.train()
    with log_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for step in range(int(train_cfg["steps"])):
            if time.perf_counter() - started > training_budget:
                stopped_by_budget = True
                break
            masks = router(x)
            pre_clip = x + masks[:, :1] * da + masks[:, 1:2] * dp
            y = pre_clip.clamp(-1.0, 1.0)
            y_noisy, noise_scale = add_gaussian_noise(
                y, train_cfg["snr_db"], generator=noise_gen
            )
            p_a, bits = audio_outputs(models.base_det, y_noisy)
            c_p = internal_perth_confidence(models.perth.perth_net, y_noisy)
            loss_a = audio_presence_bce(p_a)
            loss_p = perth_confidence_loss(c_p)
            loss_w_norm, loss_w_raw = waveform_mse(y, x, normalize=True)
            loss_q = quiet_loss(x, masks)
            loss_r = reg_loss(masks)
            total = compose_total(loss_a, loss_p, loss_w_norm, loss_q, loss_r, weights)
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
            mstats = mask_stats(masks)
            row = {
                "step": step,
                "elapsed_sec": round(time.perf_counter() - started, 4),
                "lr": optimizer.param_groups[0]["lr"],
                "loss_total": float(total.detach()),
                "loss_A": float(loss_a.detach()),
                "loss_P": float(loss_p.detach()),
                "loss_wav_norm": float(loss_w_norm.detach()),
                "loss_wav_raw": float(loss_w_raw.detach()),
                "loss_quiet": float(loss_q.detach()),
                "loss_reg": float(loss_r.detach()),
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
                "snr_db": snr_db(x, y),
                "clip_fraction_pre": float((pre_clip.abs() > 1.0).float().mean()),
                "clip_fraction_after": clip_fraction(y),
                "noise_scale_mean": float(noise_scale.mean().detach()),
                "A_presence": float(p_a.mean().detach()),
                "A_bit_acc": bit_accuracy(bits, message),
                "P_confidence_raw": float(c_p.mean().detach()),
                "P_confidence_clipped": float(c_p.clamp(0, 1).mean().detach()),
            }
            writer.writerow(row)
            handle.flush()
            rows.append(row)
            if step % int(train_cfg["checkpoint_every"]) == 0:
                save_checkpoint(outdir / "checkpoints" / f"router_step_{step:04d}.pt",
                                router, optimizer, step, config, "Phase 1 single-batch")
            torch.nn.utils.clip_grad_norm_(params, train_cfg["grad_clip"])
            optimizer.step()
            scheduler.step()
    elapsed = time.perf_counter() - started
    return {
        "steps_completed": len(rows),
        "requested_steps": int(train_cfg["steps"]),
        "elapsed_sec": round(elapsed, 3),
        "truncated_by_budget": bool(stopped_by_budget and len(rows) < int(train_cfg["steps"])),
        "stopped_by_budget": stopped_by_budget,
        "training_budget_sec": training_budget,
        "rows": len(rows),
        "failure": failure,
        "optimizer_parameter_names": [name for name, p in router.named_parameters()
                                      if p.requires_grad],
        "optimizer_parameter_tensor_count": len(params),
        "optimizer_parameter_element_count": int(sum(p.numel() for p in params)),
        "optimizer_parameters_only_router": bool(optimizer_parameters_only_router),
        "optimizer_overlaps_frozen": bool(optimizer_overlaps_frozen),
    }


def silence_gate(x: torch.Tensor, threshold: float = 0.01) -> torch.Tensor:
    envelope = F.avg_pool1d(x.abs(), 513, stride=1, padding=256)
    return (envelope >= threshold).float()


def make_candidates(x: torch.Tensor, da: torch.Tensor, dp: torch.Tensor,
                    masks_init: torch.Tensor, masks_final: torch.Tensor) -> dict:
    one = torch.ones_like(masks_init)
    half = torch.full_like(masks_init, 0.5)
    gate = silence_gate(x)
    gate_masks = torch.cat([gate, gate], dim=1)
    fixed_75_25 = torch.cat([torch.full_like(gate, 0.75), torch.full_like(gate, 0.25)], dim=1)
    fixed_25_75 = torch.cat([torch.full_like(gate, 0.25), torch.full_like(gate, 0.75)], dim=1)

    def routed(masks):
        pre_clip = x + masks[:, :1] * da + masks[:, 1:2] * dp
        return pre_clip.clamp(-1.0, 1.0), masks, float((pre_clip.abs() > 1.0).float().mean())

    return {
        "clean": (x, None, 0.0),
        "Zero": routed(torch.zeros_like(one)),
        "A_only": routed(torch.cat([torch.ones_like(gate), torch.zeros_like(gate)], dim=1)),
        "P_only": routed(torch.cat([torch.zeros_like(gate), torch.ones_like(gate)], dim=1)),
        "Parallel_A_P": routed(one),
        "Fixed_0.5_0.5": routed(half),
        "Fixed_0.75_0.25": routed(fixed_75_25),
        "Fixed_0.25_0.75": routed(fixed_25_75),
        "Fixed_silence_gate": routed(gate_masks),
        "Learned_init": routed(masks_init),
        "Learned_final": routed(masks_final),
    }


def summarize_degeneration(rows: list[dict]) -> dict:
    usable = [r for r in rows if r.get("mask_stats")]
    if not usable:
        return {"degenerate": None, "n": 0}
    A = [r["mask_stats"]["A"] for r in usable]
    P = [r["mask_stats"]["P"] for r in usable]
    A_mean = float(np.mean([s["mean"] for s in A]))
    P_mean = float(np.mean([s["mean"] for s in P]))
    flags = {
        "A_all_zero": bool(all(s["frac_lt_0.01"] >= 0.999 for s in A)),
        "A_all_one": bool(all(s["frac_gt_0.99"] >= 0.999 for s in A)),
        "P_all_zero": bool(all(s["frac_lt_0.01"] >= 0.999 for s in P)),
        "P_all_one": bool(all(s["frac_gt_0.99"] >= 0.999 for s in P)),
        "A_constant": bool(all(s["std"] <= 1e-4 for s in A)),
        "P_constant": bool(all(s["std"] <= 1e-4 for s in P)),
        "single_channel_suppressed": bool(
            (A_mean < 0.01 and P_mean > 0.10)
            or (P_mean < 0.01 and A_mean > 0.10)
        ),
    }
    corrs = [r["mask_stats"]["A_vs_P"]["corr_mean"] for r in usable
             if r["mask_stats"]["A_vs_P"]["corr_mean"] is not None]
    flags["channels_identical"] = bool(corrs and float(np.mean(corrs)) > 0.999)
    flags["degenerate"] = bool(
        flags["A_all_zero"] or flags["A_all_one"] or flags["P_all_zero"]
        or flags["P_all_one"] or flags["single_channel_suppressed"]
        or flags["channels_identical"]
    )
    return {
        "n": len(usable),
        "A_mean": A_mean,
        "P_mean": P_mean,
        "A_saturation_frac_gt_0.99": float(np.mean([s["frac_gt_0.99"] for s in A])),
        "P_saturation_frac_gt_0.99": float(np.mean([s["frac_gt_0.99"] for s in P])),
        "A_silence_frac_lt_0.01": float(np.mean([s["frac_lt_0.01"] for s in A])),
        "P_silence_frac_lt_0.01": float(np.mean([s["frac_lt_0.01"] for s in P])),
        "A_vs_P_corr_mean": float(np.mean(corrs)) if corrs else None,
        **flags,
    }


def paired_deltas(by_id: dict, left: str, right: str, metric: str) -> list[dict]:
    rows = []
    for sample_id, candidates in by_id.items():
        if left not in candidates or right not in candidates:
            continue
        left_value = candidates[left].get(metric)
        right_value = candidates[right].get(metric)
        if left_value is None or right_value is None:
            continue
        rows.append({
            "sample_id": sample_id,
            "speaker_id": int(candidates[left]["speaker_id"]),
            "delta": float(left_value) - float(right_value),
            "left": float(left_value),
            "right": float(right_value),
        })
    return rows


def evaluate(models, router_init: MaskNetAP, router_final: MaskNetAP,
             batches: dict, message: torch.Tensor, config: dict,
             outdir: Path) -> dict:
    records = []
    mask_histograms = {}
    for set_name, batch in batches.items():
        x_all, da_all, dp_all = batch["x"], batch["da"], batch["dp"]
        for index, record in enumerate(batch["records"]):
            x = x_all[index:index + 1]
            da = da_all[index:index + 1]
            dp = dp_all[index:index + 1]
            with torch.no_grad():
                router_init.eval()
                router_final.eval()
                masks_init = router_init(x)
                masks_final = router_final(x)
                candidates = make_candidates(x, da, dp, masks_init, masks_final)
            noise_seed = config["training"]["noise_seed"] + int(record["speaker_id"]) + index
            for candidate, (y, masks, pre_clip_fraction) in candidates.items():
                if candidate in {"Learned_init", "Learned_final"} and masks is not None:
                    key = f"{set_name}:{candidate}"
                    histogram = mask_histograms.setdefault(
                        key, {"A": np.zeros(40), "P": np.zeros(40), "n": 0}
                    )
                    array = masks[0].detach().cpu().numpy()
                    for channel, name in enumerate(("A", "P")):
                        counts, _ = np.histogram(array[channel], bins=40, range=(0.0, 1.0))
                        histogram[name] += counts
                    histogram["n"] += array.shape[1]
                for condition in ("clean", "GN20"):
                    y_eval = y
                    if condition == "GN20":
                        y_eval, _ = add_gaussian_noise(
                            y, 20.0, generator=torch.Generator().manual_seed(noise_seed)
                        )
                    metrics = score_candidate(
                        models, x, y_eval, message,
                        include_quality=(condition == "clean" and candidate != "clean"),
                        pre_clip_fraction=pre_clip_fraction,
                    )
                    records.append({
                        "set": set_name,
                        "candidate": candidate,
                        "condition": condition,
                        "sample_id": record["id"],
                        "speaker_id": record["speaker_id"],
                        "mask_stats": (mask_stats(masks) if masks is not None else None),
                        **metrics,
                    })

    histogram_payload = {}
    for key, histogram in mask_histograms.items():
        n = max(1, histogram["n"])
        histogram_payload[key] = {
            "n_samples": int(histogram["n"]),
            "A": (histogram["A"] / n).tolist(),
            "P": (histogram["P"] / n).tolist(),
        }
    json_dump(outdir / "eval_records.json", {
        "schema": "a045.masknet_ap.eval_records.v1",
        "generated_at": utc_now(),
        "identity": config["identity"],
        "records": records,
    })

    summary = {}
    summary_keys = (
        "A_presence", "A_presence_p10", "A_presence_p90", "A_bit_acc",
        "P_confidence_internal_raw", "P_confidence_internal",
        "P_confidence_public", "snr_db", "pesq_wb", "stoi",
        "clip_fraction_pre", "clip_fraction_after",
    )
    for set_name in batches:
        summary[set_name] = {}
        for condition in ("clean", "GN20"):
            summary[set_name][condition] = {}
            subset = [r for r in records if r["set"] == set_name and r["condition"] == condition]
            for candidate in sorted({r["candidate"] for r in subset}):
                rows = [r for r in subset if r["candidate"] == candidate]
                entry = {}
                for key in summary_keys:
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
                        "mean": float(np.mean(exact)), "std": float(np.std(exact)),
                        "n": len(exact),
                    }
                summary[set_name][condition][candidate] = entry

    paired = {}
    paired_init = {}
    validation = [r for r in records if r["set"] == "validation" and r["condition"] == "clean"]
    by_id = {}
    for row in validation:
        by_id.setdefault(row["sample_id"], {})[row["candidate"]] = row
    for metric in ("A_presence", "A_bit_acc", "P_confidence_public",
                   "P_confidence_internal", "snr_db", "pesq_wb", "stoi"):
        rows = paired_deltas(by_id, "Learned_final", "Parallel_A_P", metric)
        deltas = [row["delta"] for row in rows]
        paired[metric] = {
            "n": len(deltas),
            "n_speakers": len({row["speaker_id"] for row in rows}),
            "mean_delta": float(np.mean(deltas)) if deltas else None,
            "min_delta": float(np.min(deltas)) if deltas else None,
            "max_delta": float(np.max(deltas)) if deltas else None,
            "learned_mean": float(np.mean([row["left"] for row in rows])) if rows else None,
            "parallel_mean": float(np.mean([row["right"] for row in rows])) if rows else None,
            "paired_bootstrap95": paired_bootstrap_ci(deltas),
            "speaker_cluster_bootstrap95": speaker_cluster_bootstrap_ci(rows, "delta"),
        }
        init_rows = paired_deltas(by_id, "Learned_init", "Parallel_A_P", metric)
        init_deltas = [row["delta"] for row in init_rows]
        paired_init[metric] = {
            "n": len(init_deltas),
            "mean_delta": float(np.mean(init_deltas)) if init_deltas else None,
            "paired_bootstrap95": paired_bootstrap_ci(init_deltas),
        }

    margins = config["validation_margins"]
    margin_map = {
        "A_presence": margins["A_presence_mean_delta_min"],
        "P_confidence_public": margins["P_confidence_mean_delta_min"],
        "A_bit_acc": margins["A_bit_acc_delta_min"],
        "snr_db": margins["snr_gain_db_min"],
        "pesq_wb": margins["pesq_delta_min"],
        "stoi": margins["stoi_delta_min"],
    }
    equivalence = {}
    for metric, margin in margin_map.items():
        lower = paired[metric]["speaker_cluster_bootstrap95"][0]
        equivalence[metric] = {
            "required_lower_bound": margin,
            "observed_speaker_cluster_lower_bound": lower,
            "passed": bool(lower is not None and lower >= margin),
        }
    mask_degeneration = {
        set_name: {
            candidate: summarize_degeneration(
                [
                    r for r in records
                    if r["set"] == set_name and r["candidate"] == candidate
                    and r["condition"] == "clean"
                ]
            )
            for candidate in ("Learned_init", "Learned_final")
        }
        for set_name in batches
    }
    result = {
        "schema": "a045.masknet_ap.eval_summary.v1",
        "generated_at": utc_now(),
        "identity": config["identity"],
        "summary": summary,
        "paired_validation_learned_final_minus_parallel": paired,
        "paired_validation_learned_init_minus_parallel": paired_init,
        "equivalence_margins": margins,
        "equivalence_check": equivalence,
        "equivalence_all_pass": bool(equivalence and all(
            entry["passed"] for entry in equivalence.values()
        )),
        "mask_degeneration": mask_degeneration,
        "mask_histograms": {
            "bins": {"edges": np.linspace(0.0, 1.0, 41).tolist()},
            "sets": histogram_payload,
        },
        "notes": [
            "All scores are raw; no threshold or TPR/FPR is computed in Phase 1.",
            "GN20 detection uses the same 20 dB Gaussian channel as training; quality metrics are clean-only.",
            "Equivalence is a predefined lower-bound margin test on four validation speakers, not a 'non-significant difference' claim.",
            "Four speakers make the speaker-cluster interval coarse; this is a pilot, not a paper-scale result.",
        ],
    }
    json_dump(outdir / "eval_summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="masknet_ap/configs/phase01.json")
    parser.add_argument("--outdir", default="evidence/bench/masknet_phase01")
    parser.add_argument("--phase0-only", action="store_true")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--max-seconds", type=float, default=None)
    args = parser.parse_args()

    config = json.loads((REPO / args.config).read_text())
    if args.steps is not None:
        config["training"]["steps"] = args.steps
    if args.max_seconds is not None:
        config["training"]["max_seconds"] = args.max_seconds
    torch.set_num_threads(int(config["training"]["threads"]))
    outdir = REPO / args.outdir
    if outdir.exists() and any(outdir.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty outdir: {outdir}")
    outdir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    split = build_split()
    split_path = outdir / "split.json"
    if split_path.exists():
        verify_split_file(split_path, split)
    else:
        json_dump(split_path, split)
    json_dump(outdir / "config_resolved.json", config)
    (outdir / "command.txt").write_text(
        " ".join([sys.executable, *sys.argv]) + "\n"
    )

    message = message_tensor(MESSAGE)
    models = load_models(load_mask=False, threads=int(config["training"]["threads"]))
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
    router = make_router(config["router"], int(config["training"]["seed"]))
    historical = historical_checkpoint_metadata(REPO / "weights/masknet.pt", router)
    train_batch = load_batch(
        models, split["phase1_batch"], config["training"]["crop_seconds"], message
    )
    val_batch = load_batch(
        models, split["phase1_validation"], config["training"]["crop_seconds"], message
    )

    phase0 = phase0_checks(
        models, router, train_batch, split["phase1_validation"], config,
        message, frozen_before, historical,
    )
    json_dump(outdir / "phase0_checks.json", phase0)
    if args.phase0_only:
        json_dump(outdir / "run_meta.json", {
            "schema": "a045.masknet_ap.run_meta.v1",
            "generated_at": utc_now(),
            "status": "PHASE0_ONLY",
            "identity": config["identity"],
            "config_sha256": sha256_file(outdir / "config_resolved.json"),
            "split_sha256": sha256_file(split_path),
            "frozen_parameter_count": frozen_parameter_count,
            "frozen_before": frozen_before,
            "phase0_pass": phase0["pass"],
            "total_elapsed_sec": round(time.perf_counter() - started, 3),
            "test_used": False,
            "test_used_for_training_or_tuning": False,
            "calibration_used": False,
        })
        print(json.dumps({"phase0_pass": phase0["pass"]}, indent=2))
        return

    save_checkpoint(outdir / "checkpoints" / "router_init.pt", router, None, 0, config,
                    "Phase 1 random init")
    training = train_router(
        models, router, train_batch, message, config, outdir, frozen_param_ids
    )
    save_checkpoint(outdir / "checkpoints" / "router_final.pt", router, None,
                    training["steps_completed"], config, "Phase 1 final")

    frozen_after = {
        name: module_state_hash(module) for name, module in frozen_modules.items()
    }
    frozen_unchanged = frozen_after == {
        name: frozen_before[name]["state_sha256"] for name in frozen_after
    }
    if not frozen_unchanged:
        raise RuntimeError("frozen weights changed during training")

    meta = {
        "schema": "a045.masknet_ap.run_meta.v1",
        "generated_at": utc_now(),
        "identity": config["identity"],
        "config_path": args.config,
        "config_sha256": sha256_file(outdir / "config_resolved.json"),
        "split_sha256": sha256_file(split_path),
        "manifest_sha256": sha256_file(REPO / "data/bench/manifest.json"),
        "command": (outdir / "command.txt").read_text().strip(),
        "weights": {
            "audioseal_generator": sha256_file(REPO / "weights/converted/generator_base.restricted.pt"),
            "audioseal_detector": sha256_file(REPO / "weights/converted/detector_base.restricted.pt"),
            "historical_masknet": historical["file_sha256"],
            "perth_state_sha256": frozen_before["perth_net"]["state_sha256"],
        },
        "environment": {
            "torch": torch.__version__,
            "torchaudio": __import__("torchaudio").__version__,
            "cuda": torch.version.cuda,
            "threads": int(config["training"]["threads"]),
            "cpu_count": torch.get_num_threads(),
        },
        "frozen_before": frozen_before,
        "frozen_after": frozen_after,
        "frozen_unchanged": bool(frozen_unchanged),
        "frozen_parameter_count": frozen_parameter_count,
        "optimizer": {
            "parameter_tensor_count": training["optimizer_parameter_tensor_count"],
            "parameter_element_count": training["optimizer_parameter_element_count"],
            "parameters_only_router": training["optimizer_parameters_only_router"],
            "overlaps_frozen": training["optimizer_overlaps_frozen"],
            "parameter_names": training["optimizer_parameter_names"],
        },
        "phase0_pass": phase0["pass"],
        "router_init_state_sha256": phase0["router"]["state_sha256"],
        "router_final_state_sha256": module_state_hash(router),
        "phase0_consistency": {
            "passed": phase0["perth_consistency"]["passed"],
            "torchaudio_path_vs_public": phase0["perth_consistency"]["torchaudio_path_vs_public"],
            "librosa_control_vs_public": phase0["perth_consistency"]["librosa_control_vs_public"],
            "pearson_r": phase0["perth_consistency"]["pearson_r"],
        },
        "training": training,
        "total_elapsed_sec": round(time.perf_counter() - started, 3),
        "peak_rss_mb": round(rss_mb(), 1),
        "test_used": False,
        "test_loaded": False,
        "test_used_for_training_or_tuning": False,
        "calibration_used": False,
        "official_weights_modified": False,
        "authors_masknet_used": False,
        "max_seconds_cap": float(config["training"]["max_seconds"]),
    }

    if training["failure"]:
        meta["status"] = "FAILED_TRAINING"
        json_dump(outdir / "run_meta.json", meta)
        print(json.dumps({"status": meta["status"], "failure": training["failure"]}, indent=2))
        return

    meta["status"] = "EVALUATING"
    json_dump(outdir / "run_meta.json", meta)
    init_state = torch.load(outdir / "checkpoints" / "router_init.pt",
                            map_location="cpu", weights_only=True)["router_state"]
    router_init = make_router(config["router"], int(config["training"]["seed"]))
    router_init.load_state_dict(init_state)
    router_init.eval()
    if module_state_hash(router_init) != phase0["router"]["state_sha256"]:
        raise RuntimeError("router_init checkpoint does not match Phase 0 state")
    if module_state_hash(router) == phase0["router"]["state_sha256"]:
        raise RuntimeError("router weights did not change during training")
    router.eval()
    eval_started = time.perf_counter()
    eval_summary = evaluate(
        models, router_init, router,
        {"train": train_batch, "validation": val_batch}, message, config, outdir,
    )
    meta["evaluation_elapsed_sec"] = round(time.perf_counter() - eval_started, 3)
    meta["total_elapsed_sec"] = round(time.perf_counter() - started, 3)
    meta["peak_rss_mb"] = round(rss_mb(), 1)
    meta["status"] = (
        "PHASE1_COMPLETED_BUDGET" if training["stopped_by_budget"]
        else "PHASE1_COMPLETED"
    )
    meta["equivalence_all_pass"] = eval_summary["equivalence_all_pass"]
    meta["mask_degeneration"] = eval_summary["mask_degeneration"]
    meta["wall_clock_under_cap"] = bool(
        meta["total_elapsed_sec"] <= float(config["training"]["max_seconds"])
    )
    json_dump(outdir / "run_meta.json", meta)
    print(json.dumps({
        "status": meta["status"],
        "phase0_pass": phase0["pass"],
        "steps": training["steps_completed"],
        "training_elapsed_sec": training["elapsed_sec"],
        "total_elapsed_sec": meta["total_elapsed_sec"],
        "frozen_unchanged": frozen_unchanged,
        "optimizer_parameters_only_router": training["optimizer_parameters_only_router"],
        "equivalence_all_pass": eval_summary["equivalence_all_pass"],
        "mask_degeneration": eval_summary["mask_degeneration"],
    }, indent=2))


if __name__ == "__main__":
    main()