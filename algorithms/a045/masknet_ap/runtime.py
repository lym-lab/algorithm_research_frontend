"""Runtime checks and scoring for the independent MaskNet implementation."""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
import torchaudio

SR = 16000
PERTH_SR = 32000


def module_state_hash(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def freeze_module(module: torch.nn.Module) -> dict:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return {
        "trainable_parameters": sum(p.numel() for p in module.parameters() if p.requires_grad),
        "all_requires_grad_false": all(not p.requires_grad for p in module.parameters()),
        "state_sha256": module_state_hash(module),
    }


def internal_perth_confidence(perth_net: torch.nn.Module, y: torch.Tensor) -> torch.Tensor:
    """Differentiable 16 kHz -> 32 kHz PerTh decoder confidence path."""
    if y.ndim == 3:
        if y.shape[1] != 1:
            raise ValueError(f"expected one audio channel, got {tuple(y.shape)}")
        wav = y.squeeze(1)
    elif y.ndim == 2:
        wav = y
    elif y.ndim == 1:
        wav = y.unsqueeze(0)
    else:
        raise ValueError(f"unsupported waveform shape {tuple(y.shape)}")
    wav32 = torchaudio.functional.resample(wav, SR, PERTH_SR)
    magnitude, _ = perth_net.ap.signal_to_magphase(wav32)
    if magnitude.ndim == 2:
        magnitude = magnitude.unsqueeze(0)
    return perth_net.decoder(magnitude)


def audio_outputs(detector: torch.nn.Module, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    presence, bits = detector(y, sample_rate=SR)
    return presence[:, 1, :], bits


def bit_accuracy(bits: torch.Tensor, message: torch.Tensor) -> float:
    return float(((bits >= 0.5) == message.bool()).float().mean().detach())


def mask_stats(masks: torch.Tensor) -> dict:
    m = masks.detach().cpu().numpy()
    flat = m.reshape(m.shape[0], 2, -1)
    out = {}
    for index, name in enumerate(("A", "P")):
        values = flat[:, index, :].ravel()
        out[name] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "min": float(values.min()),
            "max": float(values.max()),
            "p10": float(np.percentile(values, 10)),
            "p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)),
            "frac_gt_0.99": float((values > 0.99).mean()),
            "frac_lt_0.01": float((values < 0.01).mean()),
            "frac_lt_0.10": float((values < 0.10).mean()),
        }
    correlations = []
    mean_abs_differences = []
    for batch_index in range(flat.shape[0]):
        a = flat[batch_index, 0]
        p = flat[batch_index, 1]
        if np.std(a) > 1e-12 and np.std(p) > 1e-12:
            correlations.append(float(np.corrcoef(a, p)[0, 1]))
        mean_abs_differences.append(float(np.abs(a - p).mean()))
    out["A_vs_P"] = {
        "corr_mean": float(np.mean(correlations)) if correlations else None,
        "mean_abs_diff": float(np.mean(mean_abs_differences)),
    }
    return out


def snr_db(clean: torch.Tensor, watermarked: torch.Tensor) -> float | None:
    clean_power = clean.square().mean()
    residual_power = (watermarked - clean).square().mean()
    if float(residual_power) < 1e-12 or float(clean_power) < 1e-12:
        return None
    return float(10.0 * torch.log10(clean_power / residual_power).detach())


def clip_fraction(y: torch.Tensor) -> float:
    return float((y.abs() > 1.0).float().mean().detach())


def quality_metrics(clean: torch.Tensor, watermarked: torch.Tensor) -> dict:
    from pesq import pesq
    from pystoi import stoi

    c = clean.flatten().cpu().numpy().astype(np.float64)
    w = watermarked.flatten().cpu().numpy().astype(np.float64)
    n = min(len(c), len(w))
    c, w = c[:n], w[:n]
    out = {"snr_db": snr_db(clean[..., :n], watermarked[..., :n])}
    try:
        out["pesq_wb"] = float(pesq(SR, c, w, "wb"))
    except Exception as exc:
        out["pesq_wb"] = None
        out["pesq_error"] = f"{type(exc).__name__}: {exc}"
    try:
        out["stoi"] = float(stoi(c, w, SR, extended=False))
    except Exception as exc:
        out["stoi"] = None
        out["stoi_error"] = f"{type(exc).__name__}: {exc}"
    return out


def public_perth_confidence(perth_watermarker, y: torch.Tensor) -> float:
    value = perth_watermarker.get_watermark(
        y[0, 0].detach().cpu().numpy(), sample_rate=SR, round=False
    )
    return float(np.asarray(value, dtype=np.float64).mean())


def librosa_decoder_confidence(perth_net: torch.nn.Module, y: torch.Tensor) -> torch.Tensor:
    """Non-differentiable control path that mirrors get_watermark exactly.

    It exists only to separate resampler effects from decoder-path effects in
    the Phase 0 consistency audit.
    """
    import librosa

    array = y[0, 0].detach().cpu().numpy().astype(np.float32)
    array = librosa.resample(
        array, orig_sr=SR, target_sr=PERTH_SR, res_type="polyphase"
    )
    tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
    magnitude, _ = perth_net.ap.signal_to_magphase(tensor)
    return perth_net.decoder(magnitude[None])[0]


def score_candidate(models, x: torch.Tensor, y: torch.Tensor,
                    message: torch.Tensor, include_quality: bool = True,
                    pre_clip_fraction: float | None = None) -> dict:
    with torch.no_grad():
        p_a, bits = audio_outputs(models.base_det, y)
        p_internal_raw = internal_perth_confidence(models.perth.perth_net, y)
        p_internal = float(p_internal_raw.clamp(0.0, 1.0).mean())
        p_public = public_perth_confidence(models.perth, y)
        result = {
            "A_presence": float(p_a.mean()),
            "A_presence_p10": float(torch.quantile(p_a.flatten(), 0.10)),
            "A_presence_p90": float(torch.quantile(p_a.flatten(), 0.90)),
            "A_bit_acc": bit_accuracy(bits, message),
            "A_bits_exact": bool(((bits >= 0.5) == message.bool()).all()),
            "P_confidence_internal_raw": float(p_internal_raw.mean()),
            "P_confidence_internal": p_internal,
            "P_confidence_public": p_public,
            "P_internal_minus_public": p_internal - p_public,
            "clip_fraction_pre": pre_clip_fraction,
            "clip_fraction_after": clip_fraction(y),
        }
        if include_quality:
            result.update(quality_metrics(x, y))
        return result


def paired_bootstrap_ci(differences: list[float], n_boot: int = 5000,
                        seed: int = 20261127) -> list[float]:
    values = np.asarray(differences, dtype=np.float64)
    if values.size == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def speaker_cluster_bootstrap_ci(records: list[dict], value_key: str,
                                 n_boot: int = 5000,
                                 seed: int = 20261127) -> list[float]:
    by_speaker: dict[int, list[float]] = {}
    for record in records:
        by_speaker.setdefault(record["speaker_id"], []).append(float(record[value_key]))
    if not by_speaker:
        return [None, None]
    speakers = list(by_speaker)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        chosen = rng.choice(speakers, size=len(speakers), replace=True)
        vals = [v for sid in chosen for v in by_speaker[sid]]
        draws.append(float(np.mean(vals)))
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]