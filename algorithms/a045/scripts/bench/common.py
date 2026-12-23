"""Shared, auditable pipeline for the A045 next-stage experiments.

Identity discipline:
  * A       = official AudioSeal generator + official detector;
  * A_T     = the released step-600 adapted generator/detector, including the
              historical constrain + power-cap construction;
  * P       = PerTh generator/decoder confidence, not an independent detector;
  * Parallel= A + P, alpha=1;
  * PA-TFM  = this project's Eq. 4 implementation with self-chosen constants;
  * MaskNet = historical v0.2.0-latent600 router, only a diagnostic.

Every score is raw.  No threshold is applied in this module.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

REPO = Path(__file__).resolve().parents[2]
WORKTREE = REPO / "history-cebe3e6"
if not WORKTREE.is_dir():
    WORKTREE = REPO.parent / "history-cebe3e6"
UPSTREAM_SRC = WORKTREE / "src"
SR = 16000
MESSAGE = "1010000001000101"

for _p in (str(UPSTREAM_SRC), str(REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audioseal_st.models import MaskNet, audioseal_outputs  # noqa: E402
from audioseal_st.quiet_methods_v2 import constrain  # noqa: E402
import patfm  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_wave(path: Path) -> torch.Tensor:
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(wav.mean(axis=1).copy()).view(1, 1, -1)
    if sr != SR:
        x = torchaudio.functional.resample(x, sr, SR)
    return x


def quantiles(values: np.ndarray) -> dict:
    a = np.asarray(values, dtype=np.float64).ravel()
    return {
        "min": float(a.min()), "max": float(a.max()), "mean": float(a.mean()),
        "std": float(a.std()), "p10": float(np.percentile(a, 10)),
        "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
        "frac_gt_0.99": float((a > 0.99).mean()),
        "frac_lt_0.5": float((a < 0.5).mean()),
    }


@dataclass
class Models:
    base_gen: torch.nn.Module
    adapted_gen: torch.nn.Module
    base_det: torch.nn.Module
    adapted_det: torch.nn.Module
    perth: object
    mask: torch.nn.Module | None = None
    load_seconds: float = 0.0
    versions: dict = field(default_factory=dict)


def load_models(load_mask: bool = True, threads: int = 2) -> Models:
    torch.set_num_threads(threads)
    started = time.time()
    from audioseal import AudioSeal
    import perth

    converted_gen = REPO / "weights/converted/generator_base.restricted.pt"
    converted_det = REPO / "weights/converted/detector_base.restricted.pt"
    base_gen = AudioSeal.load_generator(str(converted_gen), nbits=16)
    adapted_gen = AudioSeal.load_generator(str(converted_gen), nbits=16)
    adapted_gen.load_state_dict(torch.load(REPO / "weights/generator.pt",
                                           map_location="cpu", weights_only=True))
    base_det = AudioSeal.load_detector(str(converted_det), nbits=16)
    adapted_det = AudioSeal.load_detector(str(converted_det), nbits=16)
    adapted_det.load_state_dict(torch.load(REPO / "weights/detector.pt",
                                            map_location="cpu", weights_only=True))
    pm = perth.PerthImplicitWatermarker(device="cpu")
    pm.perth_net.eval()
    for m in (base_gen, adapted_gen, base_det, adapted_det):
        m.eval()
    mask = None
    if load_mask:
        cfg = json.loads((WORKTREE / "configs/masknet.json").read_text())
        mask = MaskNet(**cfg)
        mask.load_state_dict(torch.load(REPO / "weights/masknet.pt",
                                        map_location="cpu", weights_only=True), strict=True)
        mask.eval()
    return Models(
        base_gen=base_gen, adapted_gen=adapted_gen, base_det=base_det,
        adapted_det=adapted_det, perth=pm, mask=mask,
        load_seconds=round(time.time() - started, 4),
        versions={
            "torch": torch.__version__,
            "torchaudio": torchaudio.__version__,
            "cuda": torch.version.cuda,
            "perth_internal_sr": int(pm.perth_net.hp.sample_rate),
        },
    )


def message_tensor(message: str = MESSAGE) -> torch.Tensor:
    if len(message) != 16 or set(message) - {"0", "1"}:
        raise ValueError("message must be 16 binary digits")
    return torch.tensor([[float(b) for b in message]])


def make_residuals(models: Models, x: torch.Tensor, message: str = MESSAGE) -> dict:
    """A_T uses the historical constrain/power-cap; A is the official residual."""
    msg = message_tensor(message)
    n = x.shape[-1]
    t0 = time.time()
    with torch.inference_mode():
        da = constrain(x, models.adapted_gen.get_watermark(x, SR, message=msg), "calibrated")
        da = (x + da).clamp(-1, 1) - x
        db = (x + models.base_gen.get_watermark(x, SR, message=msg)).clamp(-1, 1) - x
        da = da * (db.square().mean(-1, keepdim=True)
                   / da.square().mean(-1, keepdim=True).clamp_min(1e-12)).sqrt().clamp(max=1)
        px = np.asarray(models.perth.apply_watermark(
            x.flatten().cpu().numpy(), sample_rate=SR), dtype=np.float32).reshape(-1)
        px = np.pad(px[:n], (0, max(0, n - len(px))))
        dp = torch.from_numpy(px).view(1, 1, -1) - x
    return {
        "A": db, "A_T": da, "P": dp,
        "seconds": round(time.time() - t0, 4),
        "residual_power": {"A": float(db.square().mean()),
                           "A_T": float(da.square().mean()),
                           "P": float(dp.square().mean())},
    }


def build_variants(models: Models, x: torch.Tensor, residuals: dict,
                   include_mask: bool = True) -> dict:
    """Return waveforms and optional diagnostics; no threshold is used."""
    db, da, dp = residuals["A"], residuals["A_T"], residuals["P"]
    out = {
        "clean": {"waveform": x, "identity": "no watermark"},
        "A": {"waveform": (x + db).clamp(-1, 1), "identity": "official AudioSeal"},
        "A_T": {"waveform": (x + da).clamp(-1, 1),
                "identity": "released step-600 adapted AudioSeal (historical constraints)"},
        "P": {"waveform": (x + dp).clamp(-1, 1), "identity": "PerTh"},
        "Parallel_A_P": {"waveform": (x + db + dp).clamp(-1, 1),
                         "identity": "A + P, alpha=1"},
        "Parallel_AT_P": {"waveform": (x + da + dp).clamp(-1, 1),
                          "identity": "A_T + P, alpha=1"},
    }
    with torch.inference_mode():
        y_pa, (m_a, m_p), diag = patfm.fuse(x, db, dp, patfm.PatfmConfig())
        out["PA_TFM"] = {
            "waveform": y_pa.clamp(-1, 1),
            "identity": "this project's Eq.4 implementation, self-chosen constants",
            "diagnostics": diag,
        }
        if include_mask and models.mask is not None:
            for label, d_a, d_p in (("MaskNet_AT_P", da, dp), ("MaskNet_A_P", db, dp)):
                m = models.mask(x)
                if m.shape != (1, 2, x.shape[-1]):
                    raise RuntimeError(f"MaskNet shape {tuple(m.shape)}")
                out[label] = {
                    "waveform": (x + m[:, :1] * d_a + m[:, 1:2] * d_p).clamp(-1, 1),
                    "identity": "historical v0.2.0-latent600 router; not paper weights",
                    "diagnostics": {
                        "channel_A": quantiles(m[0, 0].numpy()),
                        "channel_P": quantiles(m[0, 1].numpy()),
                        "sum_mean": float((m[:, 0] + m[:, 1]).mean()),
                    },
                }
    return out


def _detector_scores(det: torch.nn.Module, wave: torch.Tensor, msg: torch.Tensor) -> dict:
    presence, bits = audioseal_outputs(det, wave)
    return {
        "presence": float(presence.mean()),
        "bit_acc": float(((bits >= 0.5) == msg.bool()).float().mean()),
        "presence_windows": int(presence.numel()),
    }


def score(models: Models, wave: torch.Tensor, message: str = MESSAGE) -> dict:
    msg = message_tensor(message)
    with torch.inference_mode():
        base = _detector_scores(models.base_det, wave, msg)
        adapted = _detector_scores(models.adapted_det, wave, msg)
        p_raw = np.asarray(models.perth.get_watermark(
            wave.flatten().cpu().numpy(), sample_rate=SR, round=False), dtype=np.float64)
        p_hard = np.asarray(models.perth.get_watermark(
            wave.flatten().cpu().numpy(), sample_rate=SR, round=True), dtype=np.float64)
    return {
        "A": base["presence"],
        "A_bit_acc": base["bit_acc"],
        "A_windows": base["presence_windows"],
        "A_T": adapted["presence"],
        "A_T_bit_acc": adapted["bit_acc"],
        "A_T_windows": adapted["presence_windows"],
        "P": float(p_raw.mean()),
        "P_rounded": float(p_hard.mean()),
        "P_return_shape": list(p_raw.shape),
    }


def quality(clean: torch.Tensor, water: torch.Tensor) -> dict:
    from pesq import pesq
    from pystoi import stoi
    c = clean.flatten().cpu().numpy().astype(np.float64)
    w = water.flatten().cpu().numpy().astype(np.float64)
    n = min(len(c), len(w))
    c, w = c[:n], w[:n]
    d = w - c
    out = {
        "snr_db": float(10 * math.log10(max(float(np.mean(c ** 2)), 1e-30)
                                         / max(float(np.mean(d ** 2)), 1e-30))),
        "residual_power": float(np.mean(d ** 2)),
        "residual_rms": float(np.sqrt(np.mean(d ** 2))),
        "max_abs_residual": float(np.max(np.abs(d))),
        "output_peak_abs": float(np.max(np.abs(w))),
        "clip_fraction": float(np.mean(np.abs(w) > 1.0)),
        "n_samples": int(n),
    }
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


def attack(wave: torch.Tensor, name: str, seed: int = 20261121) -> tuple[torch.Tensor, dict]:
    """Independent single attacks; MP3/Opus use libsndfile defaults."""
    if name == "NA":
        return wave, {"identity": True}
    if name == "GN20":
        g = torch.Generator().manual_seed(seed)
        noise = torch.randn(wave.shape, generator=g)
        noise = noise / noise.square().mean().sqrt().clamp_min(1e-12)
        scale = wave.square().mean().sqrt() * 0.1
        y = (wave + noise * scale).clamp(-1, 1)
        return y, {"noise": "gaussian", "snr_db": 20.0, "seed": seed,
                   "clip_fraction": float(((wave + noise * scale).abs() > 1).float().mean())}
    if name == "RS8":
        y = torchaudio.functional.resample(
            torchaudio.functional.resample(wave, SR, 8000), 8000, SR)
        return y[..., :wave.shape[-1]], {"intermediate_sr": 8000}
    if name == "LP3400":
        y = torchaudio.functional.lowpass_biquad(wave, SR, 3400)
        return y, {"cutoff_hz": 3400}
    if name in {"MP3", "OPUS"}:
        fmt, subtype = ("MP3", "MPEG_LAYER_III") if name == "MP3" else ("OGG", "OPUS")
        buf = io.BytesIO()
        sf.write(buf, wave.flatten().numpy(), SR, format=fmt, subtype=subtype)
        encoded = buf.getvalue()
        buf.seek(0)
        y, sr = sf.read(buf, dtype="float32", always_2d=False)
        if y.ndim == 2:
            y = y.mean(axis=1)
        y = torch.from_numpy(y.copy()).view(1, 1, -1)
        if sr != SR:
            y = torchaudio.functional.resample(y, sr, SR)
        if y.shape[-1] < wave.shape[-1]:
            y = torch.nn.functional.pad(y, (0, wave.shape[-1] - y.shape[-1]))
        y = y[..., :wave.shape[-1]]
        return y, {"codec": name, "bytes": len(encoded),
                   "approx_bitrate_kbps": round(len(encoded) * 8 / (wave.shape[-1] / SR) / 1000, 2)}
    raise ValueError(f"unknown attack {name}")


def save_float(path: Path, wave: torch.Tensor, sr: int = SR) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave.flatten().numpy(), sr, subtype="FLOAT")
    return {"path": str(path), "sha256": sha256_file(path),
            "bytes": path.stat().st_size, "subtype": "FLOAT"}


def save_pcm16(path: Path, wave: torch.Tensor, sr: int = SR) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave.flatten().numpy(), sr, subtype="PCM_16")
    return {"path": str(path), "sha256": sha256_file(path),
            "bytes": path.stat().st_size, "subtype": "PCM_16"}