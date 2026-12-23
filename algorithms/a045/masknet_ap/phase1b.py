"""Phase 1b diagnostics and repair variants for the independent MaskNet(A,P).

This module is separate from the frozen Phase 0/1 code.  It does not modify the
paper-formula implementation in ``model.py`` / ``losses.py`` / ``runtime.py``;
the only non-paper variant is explicitly labelled ``min_floor``.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .losses import (
    LossWeights, add_gaussian_noise, audio_presence_bce, compose_total,
    perth_confidence_loss, quiet_loss, reg_loss, waveform_mse,
)
from .model import MaskNetAP, RouterConfig, route
from .runtime import (
    audio_outputs, bit_accuracy, internal_perth_confidence,
    public_perth_confidence,
)
from .runtime import snr_db


TERM_KEYS = ("A", "P", "wav", "quiet", "reg")


def make_router_phase1b(router_config: dict, seed: int,
                        final_weight_scale: float = 1.0,
                        final_bias: tuple[float, float] | None = None
                        ) -> MaskNetAP:
    torch.manual_seed(int(seed))
    router = MaskNetAP(RouterConfig(**router_config))
    with torch.no_grad():
        if final_weight_scale != 1.0:
            router.out.weight.mul_(float(final_weight_scale))
        if final_bias is not None:
            router.out.bias.copy_(torch.tensor(final_bias, dtype=router.out.bias.dtype))
    return router


def build_terms(models, router: MaskNetAP, batch: dict, message: torch.Tensor,
                loss_cfg: dict, snr_db_value: float,
                noise_gen: torch.Generator) -> dict:
    x, da, dp = batch["x"], batch["da"], batch["dp"]
    masks = router(x)
    pre_clip = x + masks[:, :1] * da + masks[:, 1:2] * dp
    y = pre_clip.clamp(-1.0, 1.0)
    y_noisy, _ = add_gaussian_noise(y, snr_db_value, generator=noise_gen)
    p_a, bits = audio_outputs(models.base_det, y_noisy)
    c_p = internal_perth_confidence(models.perth.perth_net, y_noisy)
    wav_norm, wav_raw = waveform_mse(y, x, normalize=True)
    terms = {
        "A": audio_presence_bce(p_a),
        "P": perth_confidence_loss(c_p),
        "wav": wav_norm,
        "quiet": quiet_loss(x, masks),
        "reg": reg_loss(masks),
        "wav_raw": wav_raw,
    }
    if loss_cfg.get("min_mask_mean") is not None:
        floor = float(loss_cfg["min_mask_mean"])
        means = masks.mean(dim=2)
        terms["min"] = (F.relu(floor - means) ** 2).mean()
    else:
        terms["min"] = torch.zeros((), dtype=x.dtype)
    return {
        "masks": masks,
        "pre_clip": pre_clip,
        "y": y,
        "y_noisy": y_noisy,
        "p_a": p_a,
        "bits": bits,
        "c_p": c_p,
        "terms": terms,
    }


def effective_weights(loss_cfg: dict, det_norm: dict | None) -> dict:
    weights = {
        "A": float(loss_cfg["lambda_a"]),
        "P": float(loss_cfg["lambda_p"]),
        "wav": float(loss_cfg["lambda_w"]),
        "quiet": float(loss_cfg["lambda_q"]),
        "reg": float(loss_cfg["lambda_r"]),
        "min": float(loss_cfg.get("lambda_min", 0.0)),
    }
    if loss_cfg.get("normalize_detection"):
        if not det_norm:
            raise ValueError("det_norm constants required for normalization")
        weights["A"] /= float(det_norm["A"])
        weights["P"] /= float(det_norm["P"])
    return weights


def compose_phase1b(terms: dict, loss_cfg: dict, det_norm: dict | None
                    ) -> tuple[torch.Tensor, dict]:
    weights = effective_weights(loss_cfg, det_norm)
    weighted = {key: terms[key] * weights[key] for key in weights}
    total = sum(weighted.values())
    return total, weighted


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float | None:
    ln = float(torch.linalg.vector_norm(left))
    rn = float(torch.linalg.vector_norm(right))
    if ln < 1e-12 or rn < 1e-12:
        return None
    left_flat = left.reshape(-1)
    right_flat = right.reshape(-1)
    return float(torch.dot(left_flat, right_flat) / (ln * rn))


def _sign_conflict(left: torch.Tensor, right: torch.Tensor) -> float | None:
    mask = (left.abs() > 1e-12) & (right.abs() > 1e-12)
    if int(mask.sum()) == 0:
        return None
    return float(((left.sign() * right.sign()) < 0)[mask].float().mean())


def _mask_channel_stats(grad: torch.Tensor, channel: int) -> dict:
    values = grad[:, channel, :].detach().reshape(-1)
    return {
        "norm": float(torch.linalg.vector_norm(values)),
        "mean_signed": float(values.mean()),
        "mean_abs": float(values.abs().mean()),
        "frac_positive": float((values > 0).float().mean()),
        "frac_negative": float((values < 0).float().mean()),
    }


def _pairwise_cosines(vectors: dict[str, torch.Tensor]) -> dict:
    keys = sorted(vectors)
    out = {}
    for i, left in enumerate(keys):
        for right in keys[i + 1:]:
            out[f"{left}_vs_{right}"] = _cosine(vectors[left], vectors[right])
    return out


def _pairwise_sign_conflicts(mask_grads: dict[str, torch.Tensor], channel: int) -> dict:
    keys = sorted(mask_grads)
    out = {}
    for i, left in enumerate(keys):
        for right in keys[i + 1:]:
            out[f"{left}_vs_{right}"] = _sign_conflict(
                mask_grads[left][:, channel, :], mask_grads[right][:, channel, :]
            )
    return out


def gradient_diagnostics(models, router: MaskNetAP, batch: dict,
                         message: torch.Tensor, loss_cfg: dict,
                         det_norm: dict | None, snr_db_value: float,
                         noise_seed: int, state: str) -> dict:
    router.zero_grad(set_to_none=True)
    router.train()
    gen = torch.Generator().manual_seed(int(noise_seed))
    built = build_terms(models, router, batch, message, loss_cfg, snr_db_value, gen)
    masks = built["masks"]
    params = list(router.parameters())
    final_weight = router.out.weight
    final_bias = router.out.bias
    idx_w = next(i for i, p in enumerate(params) if p is final_weight)
    idx_b = next(i for i, p in enumerate(params) if p is final_bias)
    weights = effective_weights(loss_cfg, det_norm)
    term_names = list(TERM_KEYS) + (["min"] if "min" in loss_cfg else [])
    mask_grads: dict[str, torch.Tensor] = {}
    param_grads: dict[str, list[torch.Tensor | None]] = {}
    loss_values = {key: float(built["terms"][key].detach()) for key in term_names}
    for key in term_names:
        if loss_values[key] == 0.0 and key == "min":
            mask_grads[key] = torch.zeros_like(masks)
            param_grads[key] = [None] * len(params)
            continue
        grads = torch.autograd.grad(
            built["terms"][key], [masks, *params],
            retain_graph=True, allow_unused=True,
        )
        mask_grads[key] = grads[0]
        param_grads[key] = list(grads[1:])

    def flatten(indices: list[int], term: str) -> torch.Tensor:
        pieces = []
        for index in indices:
            grad = param_grads[term][index]
            pieces.append(
                torch.zeros_like(params[index]).reshape(-1)
                if grad is None else grad.detach().reshape(-1)
            )
        return torch.cat(pieces) if pieces else torch.zeros(0)

    trunk_indices = [i for i in range(len(params)) if i not in (idx_w, idx_b)]
    all_indices = list(range(len(params)))
    weighted_trunk = {}
    weighted_full = {}
    weighted_mask = {}
    for key in term_names:
        factor = weights.get(key, 0.0)
        weighted_trunk[key] = flatten(trunk_indices, key) * factor
        weighted_full[key] = flatten(all_indices, key) * factor
        weighted_mask[key] = mask_grads[key] * factor
    detection_trunk = weighted_trunk.get("A", torch.zeros(0)) + weighted_trunk.get("P", torch.zeros(0))
    detection_full = weighted_full.get("A", torch.zeros(0)) + weighted_full.get("P", torch.zeros(0))
    detection_mask_A = weighted_mask.get("A", torch.zeros_like(masks)) + weighted_mask.get("P", torch.zeros_like(masks))
    if detection_trunk.numel():
        weighted_trunk["detection"] = detection_trunk
    if detection_full.numel():
        weighted_full["detection"] = detection_full
    weighted_mask["detection"] = detection_mask_A

    param_summary = {}
    for key in term_names:
        trunk = flatten(trunk_indices, key)
        full = flatten(all_indices, key)
        final_w = param_grads[key][idx_w]
        final_b = param_grads[key][idx_b]
        param_summary[key] = {
            "trunk_norm": float(torch.linalg.vector_norm(trunk)),
            "full_norm": float(torch.linalg.vector_norm(full)),
            "final_weight_norm": (None if final_w is None else float(torch.linalg.vector_norm(final_w))),
            "final_weight_A_norm": (None if final_w is None else float(torch.linalg.vector_norm(final_w[0]))),
            "final_weight_P_norm": (None if final_w is None else float(torch.linalg.vector_norm(final_w[1]))),
            "final_bias_A": (None if final_b is None else float(final_b[0])),
            "final_bias_P": (None if final_b is None else float(final_b[1])),
        }
    weighted_param_summary = {}
    for key, vector in weighted_full.items():
        weighted_param_summary[key] = {
            "full_norm": float(torch.linalg.vector_norm(vector)),
            "relative_contribution": None,
        }
    nonzero_norms = {k: v["full_norm"] for k, v in weighted_param_summary.items()
                     if k != "detection"}
    norm_sum = sum(nonzero_norms.values())
    if norm_sum > 0:
        for key in nonzero_norms:
            weighted_param_summary[key]["relative_contribution"] = nonzero_norms[key] / norm_sum

    result = {
        "state": state,
        "loss_values": loss_values,
        "effective_weights": weights,
        "mask_gradients": {
            "A": {key: _mask_channel_stats(mask_grads[key], 0) for key in term_names},
            "P": {key: _mask_channel_stats(mask_grads[key], 1) for key in term_names},
        },
        "parameter_gradients_raw": param_summary,
        "parameter_gradients_weighted": weighted_param_summary,
        "cosine_trunk_weighted": _pairwise_cosines(weighted_trunk),
        "cosine_mask_A_weighted": _pairwise_cosines(weighted_mask),
        "cosine_mask_P_weighted": {
            f"{a}_vs_{b}": _cosine(weighted_mask[a][:, 1, :], weighted_mask[b][:, 1, :])
            for i, a in enumerate(sorted(weighted_mask))
            for b in sorted(weighted_mask)[i + 1:]
        },
        "sign_conflict_mask_A": _pairwise_sign_conflicts(mask_grads, 0),
        "sign_conflict_mask_P": _pairwise_sign_conflicts(mask_grads, 1),
        "mask_cross_channel_cosine": {
            key: _cosine(mask_grads[key][:, 0, :], mask_grads[key][:, 1, :])
            for key in term_names
        },
    }
    a_on_A = param_summary.get("A", {}).get("final_weight_A_norm")
    p_on_P = param_summary.get("P", {}).get("final_weight_P_norm")
    result["detection_final_channel_norm_ratio_P_over_A"] = (
        None if not a_on_A or not p_on_P else float(p_on_P / a_on_A)
    )
    return result


def _raw_metrics_for_batch(models, y: torch.Tensor, message: torch.Tensor) -> dict:
    p_a, bits = audio_outputs(models.base_det, y)
    return {
        "A_presence": float(p_a.mean()),
        "A_bit_acc": bit_accuracy(bits, message),
    }


def fixed_mask_scan(models, batch: dict, message: torch.Tensor,
                    levels: list[float], conditions: list[str],
                    noise_seed: int, snr_db_value: float) -> dict:
    x_all, da_all, dp_all = batch["x"], batch["da"], batch["dp"]
    records = []
    for alpha in levels:
        for beta in levels:
            y_all = (x_all + float(alpha) * da_all + float(beta) * dp_all).clamp(-1.0, 1.0)
            snr_values = [
                snr_db(x_all[i:i + 1], y_all[i:i + 1])
                for i in range(x_all.shape[0])
            ]
            for condition in conditions:
                if condition == "clean":
                    y_eval = y_all
                elif condition == "GN20":
                    noisy = []
                    for index in range(y_all.shape[0]):
                        record = batch["records"][index]
                        seed = int(noise_seed) + int(record["speaker_id"]) + index
                        y_noisy, _ = add_gaussian_noise(
                            y_all[index:index + 1], 20.0,
                            generator=torch.Generator().manual_seed(seed),
                        )
                        noisy.append(y_noisy)
                    y_eval = torch.cat(noisy, dim=0)
                else:
                    raise ValueError(condition)
                with torch.no_grad():
                    det = _raw_metrics_for_batch(models, y_eval, message)
                    p_public = [
                        public_perth_confidence(models.perth, y_eval[i:i + 1])
                        for i in range(y_eval.shape[0])
                    ]
                records.append({
                    "alpha": float(alpha),
                    "beta": float(beta),
                    "condition": condition,
                    "A_presence": det["A_presence"],
                    "A_bit_acc": det["A_bit_acc"],
                    "P_public": float(np.mean(p_public)),
                    "snr_db": (
                        float(np.mean([v for v in snr_values if v is not None]))
                        if any(v is not None for v in snr_values) else None
                    ),
                    "n": y_eval.shape[0],
                })
    summary = []
    for alpha in levels:
        for beta in levels:
            for condition in conditions:
                rows = [r for r in records
                        if r["alpha"] == alpha and r["beta"] == beta
                        and r["condition"] == condition]
                snr_values = [r["snr_db"] for r in rows if r["snr_db"] is not None]
                summary.append({
                    "alpha": float(alpha),
                    "beta": float(beta),
                    "condition": condition,
                    "A_presence_mean": float(np.mean([r["A_presence"] for r in rows])),
                    "A_bit_acc_mean": float(np.mean([r["A_bit_acc"] for r in rows])),
                    "P_public_mean": float(np.mean([r["P_public"] for r in rows])),
                    "snr_db_mean": float(np.mean(snr_values)) if snr_values else None,
                    "n": len(rows),
                })
    parallel = next(
        entry for entry in summary
        if entry["alpha"] == 1.0 and entry["beta"] == 1.0 and entry["condition"] == "clean"
    )
    bounds = {
        "A_presence_min": parallel["A_presence_mean"] - 0.02,
        "P_public_min": parallel["P_public_mean"] - 0.02,
        "A_bit_acc_min": 0.995,
        "snr_db_min": parallel["snr_db_mean"] + 1.0,
    }
    feasible = [
        entry for entry in summary
        if entry["condition"] == "clean"
        and entry["A_presence_mean"] >= bounds["A_presence_min"]
        and entry["P_public_mean"] >= bounds["P_public_min"]
        and entry["A_bit_acc_mean"] >= bounds["A_bit_acc_min"]
        and entry["snr_db_mean"] is not None
        and entry["snr_db_mean"] >= bounds["snr_db_min"]
    ]
    selected = None
    reason = None
    if feasible:
        max_snr = max(entry["snr_db_mean"] for entry in feasible)
        top = [entry for entry in feasible if abs(entry["snr_db_mean"] - max_snr) < 1e-12]
        top.sort(key=lambda entry: (
            -min(entry["A_presence_mean"] - bounds["A_presence_min"],
                 entry["P_public_mean"] - bounds["P_public_min"]),
            (entry["alpha"] - 0.75) ** 2 + (entry["beta"] - 0.75) ** 2,
        ))
        selected = (top[0]["alpha"], top[0]["beta"])
        reason = "max_snr_then_max_min_margin_then_closest_to_0.75"
    else:
        selected = (0.75, 0.75)
        reason = "fallback_0.75_no_feasible_point"
    return {
        "grid_levels": [float(v) for v in levels],
        "conditions": list(conditions),
        "records": records,
        "summary": summary,
        "parallel_reference": parallel,
        "feasibility_bounds": bounds,
        "feasible_points": feasible,
        "selected_point": {"alpha": selected[0], "beta": selected[1]},
        "selected_reason": reason,
    }


def make_eval_candidates(x: torch.Tensor, da: torch.Tensor, dp: torch.Tensor,
                         masks_init: torch.Tensor, masks_final: torch.Tensor,
                         scan_point: tuple[float, float]) -> dict:
    one = torch.ones_like(masks_init)
    half = torch.full_like(masks_init, 0.5)
    gate = silence_gate(x)
    gate_masks = torch.cat([gate, gate], dim=1)
    fixed_75_25 = torch.cat([torch.full_like(gate, 0.75), torch.full_like(gate, 0.25)], dim=1)
    fixed_25_75 = torch.cat([torch.full_like(gate, 0.25), torch.full_like(gate, 0.75)], dim=1)
    scan_masks = torch.cat([
        torch.full_like(gate, float(scan_point[0])),
        torch.full_like(gate, float(scan_point[1])),
    ], dim=1)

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
        f"Fixed_scan_{scan_point[0]:.3f}_{scan_point[1]:.3f}": routed(scan_masks),
        "Learned_init": routed(masks_init),
        "Learned_final": routed(masks_final),
    }


def make_baseline_candidates(x: torch.Tensor, da: torch.Tensor, dp: torch.Tensor,
                             scan_point: tuple[float, float]) -> dict:
    one = torch.ones(x.shape[0], 2, x.shape[-1], dtype=x.dtype)
    half = torch.full_like(one, 0.5)
    gate = silence_gate(x)
    gate_masks = torch.cat([gate, gate], dim=1)
    fixed_75_25 = torch.cat([torch.full_like(gate, 0.75), torch.full_like(gate, 0.25)], dim=1)
    fixed_25_75 = torch.cat([torch.full_like(gate, 0.25), torch.full_like(gate, 0.75)], dim=1)
    scan_masks = torch.cat([
        torch.full_like(gate, float(scan_point[0])),
        torch.full_like(gate, float(scan_point[1])),
    ], dim=1)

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
        f"Fixed_scan_{scan_point[0]:.3f}_{scan_point[1]:.3f}": routed(scan_masks),
    }


def make_learned_candidates(x: torch.Tensor, da: torch.Tensor, dp: torch.Tensor,
                            masks_init: torch.Tensor, masks_final: torch.Tensor) -> dict:
    def routed(masks):
        pre_clip = x + masks[:, :1] * da + masks[:, 1:2] * dp
        return pre_clip.clamp(-1.0, 1.0), masks, float((pre_clip.abs() > 1.0).float().mean())

    return {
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
        "A_std_mean": float(np.mean([s["std"] for s in A])),
        "P_std_mean": float(np.mean([s["std"] for s in P])),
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


def silence_gate(x: torch.Tensor, threshold: float = 0.01) -> torch.Tensor:
    envelope = F.avg_pool1d(x.abs(), 513, stride=1, padding=256)
    return (envelope >= threshold).float()