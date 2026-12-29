"""Interpretable prosody leakage probes, attribution, and risk gating.

The acoustic front end is deliberately outside autograd. Attribution starts
from named F0/energy/pause/rhythm patterns, which makes a high-risk decision
auditable and avoids claiming sample-level causality through pitch tracking.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .audio import raw_prosody_observations


PATTERN_NAMES = (
    "f0_level",
    "f0_slope",
    "f0_curvature",
    "f0_local_range",
    "energy_level",
    "energy_slope",
    "voiced",
    "pause",
    "pause_onset",
    "pause_run_length",
    "word_duration",
    "preceding_pause",
)

PROSODY_PATTERN_NAMES = PATTERN_NAMES[:6]
PAUSE_PATTERN_NAMES = ("pause", "pause_onset", "pause_run_length", "preceding_pause")


def _difference(x: Tensor, valid: Tensor | None = None) -> Tensor:
    result = torch.zeros_like(x)
    result[:, 1:] = x[:, 1:] - x[:, :-1]
    if valid is not None:
        pair = valid[:, 1:] * valid[:, :-1]
        result[:, 1:] *= pair
    return result


def _masked_local_std(x: Tensor, mask: Tensor, window: int = 5) -> Tensor:
    if window <= 0 or window % 2 != 1:
        raise ValueError("local window must be a positive odd integer")
    pad = window // 2
    values = (x * mask)[:, None]
    weights = mask[:, None]
    total = F.avg_pool1d(F.pad(values, (pad, pad)), window, stride=1) * window
    squares = F.avg_pool1d(F.pad(values.square(), (pad, pad)), window, stride=1) * window
    count = F.avg_pool1d(F.pad(weights, (pad, pad)), window, stride=1) * window
    mean = total / count.clamp_min(1.0)
    variance = (squares / count.clamp_min(1.0) - mean.square()).clamp_min(0.0)
    return variance.sqrt()[:, 0] * mask


def interpretable_prosody_patterns(observations: Tensor,
                                    rhythm: Tensor | None = None) -> Tensor:
    """Turn raw observations into 12 named, frame-level leakage patterns.

    ``observations`` is ``[B,T,3]`` raw log-F0/log-energy/VUV. F0 values are
    expressed in octaves relative to 160 Hz. Energy is utterance-normalized.
    Optional ``rhythm`` supplies log relative word duration and log preceding
    pause in its first two channels. Those two channels are zero when no word
    alignment is available.
    """
    if observations.ndim == 2:
        observations = observations[None]
    if observations.ndim != 3 or observations.shape[-1] != 3:
        raise ValueError("observations must be [B,T,3]")
    log_f0, log_energy, voiced_value = observations.unbind(dim=-1)
    voiced = (voiced_value > 0.5).to(observations.dtype)
    f0_level = ((log_f0 - math.log(160.0)) / math.log(2.0)) * voiced
    f0_slope = _difference(f0_level, voiced)
    f0_curvature = _difference(f0_slope, voiced)
    f0_local_range = 2.0 * _masked_local_std(f0_level, voiced)

    energy_mean = log_energy.mean(dim=1, keepdim=True)
    energy_std = log_energy.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
    energy_level = (log_energy - energy_mean) / energy_std
    energy_slope = _difference(energy_level)
    pause = ((voiced < 0.5) & (log_energy < -12.0)).to(observations.dtype)
    pause_onset = pause * (1.0 - F.pad(pause[:, :-1], (1, 0)))
    pause_run = torch.zeros_like(pause)
    for index in range(pause.shape[1]):
        previous = pause_run[:, index - 1] if index else torch.zeros_like(pause[:, 0])
        pause_run[:, index] = (previous + 1.0) * pause[:, index]
    # 25 frames = 0.5 s for the default 20 ms hop. Long silences saturate.
    pause_run = (pause_run / 25.0).clamp_max(1.0)

    if rhythm is None:
        word_duration = torch.zeros_like(pause)
        preceding_pause = torch.zeros_like(pause)
    else:
        if rhythm.ndim == 2:
            rhythm = rhythm[None]
        if rhythm.shape[:2] != observations.shape[:2] or rhythm.shape[-1] < 2:
            raise ValueError("rhythm must be [B,T,>=2] and align with observations")
        word_duration, preceding_pause = rhythm[..., 0], rhythm[..., 1]
    return torch.stack((
        f0_level, f0_slope, f0_curvature, f0_local_range,
        energy_level, energy_slope, voiced, pause, pause_onset,
        pause_run, word_duration, preceding_pause,
    ), dim=-1)


@torch.no_grad()
def extract_prosody_patterns(waveform: Tensor, sample_rate: int = 16_000,
                             hop_length: int = 320, frame_length: int = 640,
                             rhythm: Tensor | None = None) -> Tensor:
    observations = raw_prosody_observations(
        waveform, sample_rate=sample_rate, hop_length=hop_length,
        frame_length=frame_length,
    )
    return interpretable_prosody_patterns(observations, rhythm)


def word_rhythm_features(alignment: dict, frames: int, duration: float) -> np.ndarray:
    """Project actual word duration and preceding pause to a dense timeline."""
    words = alignment.get("words", [])
    if not words:
        raise ValueError("word rhythm extraction requires non-empty `words`")
    if frames <= 0 or duration <= 0:
        raise ValueError("frames and duration must be positive")
    intervals = [(float(word["start"]), float(word["end"])) for word in words]
    if any(start < 0 or end <= start or end > duration + 0.05 for start, end in intervals):
        raise ValueError("invalid word interval for utterance duration")
    if any(a[0] < b[1] - 1e-6 for a, b in zip(intervals[1:], intervals[:-1])):
        raise ValueError("word intervals must be ordered and non-overlapping")
    centers = (np.arange(frames, dtype=np.float64) + 0.5) * duration / frames
    durations = np.asarray([end - start for start, end in intervals], dtype=np.float64)
    median = max(float(np.median(durations)), duration / frames)
    result = np.zeros((frames, 2), dtype=np.float32)
    previous_end = 0.0
    for (start, end), word_duration in zip(intervals, durations):
        mask = (centers >= start) & (centers < end)
        result[mask, 0] = np.log(max(word_duration / median, 1e-4))
        result[mask, 1] = np.log1p(max(0.0, start - previous_end) / 0.1)
        previous_end = end
    return result


@dataclass
class ProsodyLeakageProbeConfig:
    pattern_dim: int = len(PATTERN_NAMES)
    hidden_dim: int = 64
    layers: int = 3
    num_speakers: int = 2
    dropout: float = 0.1


class _TemporalBlock(nn.Module):
    def __init__(self, channels: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.conv1 = nn.Conv1d(channels, channels, 5, padding=2)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.norm(x).transpose(1, 2)
        x = F.gelu(self.conv1(x))
        x = self.dropout(self.conv2(x)).transpose(1, 2)
        return residual + x


class ProsodyLeakageProbe(nn.Module):
    """Small temporal classifier restricted to interpretable prosody cues."""
    def __init__(self, cfg: ProsodyLeakageProbeConfig | None = None):
        super().__init__()
        self.cfg = cfg or ProsodyLeakageProbeConfig()
        if self.cfg.pattern_dim != len(PATTERN_NAMES):
            raise ValueError(f"pattern_dim must be {len(PATTERN_NAMES)}")
        if self.cfg.num_speakers < 2:
            raise ValueError("a leakage probe needs at least two speakers")
        self.input = nn.Linear(self.cfg.pattern_dim, self.cfg.hidden_dim)
        self.blocks = nn.ModuleList([
            _TemporalBlock(self.cfg.hidden_dim, self.cfg.dropout)
            for _ in range(self.cfg.layers)
        ])
        self.classifier = nn.Linear(2 * self.cfg.hidden_dim, self.cfg.num_speakers)

    def forward(self, patterns: Tensor, frame_mask: Tensor | None = None) -> Tensor:
        if patterns.ndim != 3 or patterns.shape[-1] != self.cfg.pattern_dim:
            raise ValueError(f"patterns must be [B,T,{self.cfg.pattern_dim}]")
        if frame_mask is None:
            frame_mask = torch.ones(patterns.shape[:2], dtype=torch.bool,
                                    device=patterns.device)
        if frame_mask.shape != patterns.shape[:2]:
            raise ValueError("frame_mask must be [B,T]")
        weights = frame_mask.to(patterns.dtype)[..., None]
        x = self.input(patterns) * weights
        for block in self.blocks:
            x = block(x) * weights
        count = weights.sum(dim=1).clamp_min(1.0)
        mean = (x * weights).sum(dim=1) / count
        variance = ((x - mean[:, None]).square() * weights).sum(dim=1) / count
        pooled = torch.cat((mean, variance.clamp_min(1e-8).sqrt()), dim=-1)
        return self.classifier(pooled)


def collate_probe_batch(batch: Iterable[dict[str, Tensor | str]]) -> dict[str, Tensor | list[str]]:
    items = list(batch)
    maximum = max(int(item["patterns"].shape[0]) for item in items)  # type: ignore[index]
    pattern_dim = int(items[0]["patterns"].shape[1])  # type: ignore[index]
    patterns = torch.zeros(len(items), maximum, pattern_dim)
    mask = torch.zeros(len(items), maximum, dtype=torch.bool)
    labels = torch.empty(len(items), dtype=torch.long)
    keys: list[str] = []
    for index, item in enumerate(items):
        value = item["patterns"]
        assert isinstance(value, Tensor)
        length = value.shape[0]
        patterns[index, :length] = value
        mask[index, :length] = True
        label = item["speaker"]
        labels[index] = int(label.item()) if isinstance(label, Tensor) else int(label)
        keys.append(str(item["key"]))
    return {"patterns": patterns, "frame_mask": mask, "speaker": labels, "key": keys}


def attribute_speaker(probe: ProsodyLeakageProbe, patterns: Tensor,
                      target: Tensor | None = None, frame_mask: Tensor | None = None,
                      method: str = "integrated_gradients", steps: int = 32,
                      baseline: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """Attribute a predicted/selected speaker score to every pattern frame.

    Returns signed attribution, selected target IDs, and detached logits. Probe
    parameters are not updated. ``integrated_gradients`` uses a zero (neutral)
    baseline unless an explicit baseline is supplied.
    """
    if patterns.ndim == 2:
        patterns = patterns[None]
    if frame_mask is not None and frame_mask.ndim == 1:
        frame_mask = frame_mask[None]
    if method not in {"integrated_gradients", "grad_x_input"}:
        raise ValueError("method must be integrated_gradients or grad_x_input")
    if steps <= 0:
        raise ValueError("attribution steps must be positive")
    x = patterns.detach()
    base = torch.zeros_like(x) if baseline is None else baseline.to(x)
    if base.shape != x.shape:
        raise ValueError("attribution baseline must match patterns")
    was_training = probe.training
    probe.eval()
    with torch.no_grad():
        logits = probe(x, frame_mask)
        selected = logits.argmax(dim=-1) if target is None else target.to(x.device).long().view(-1)
    if selected.shape != (x.shape[0],):
        raise ValueError("target must contain one speaker ID per utterance")

    def input_gradient(value: Tensor) -> Tensor:
        value = value.detach().requires_grad_(True)
        score = probe(value, frame_mask).gather(1, selected[:, None]).sum()
        return torch.autograd.grad(score, value, retain_graph=False)[0]

    with torch.enable_grad():
        if method == "grad_x_input":
            attribution = input_gradient(x) * (x - base)
        else:
            gradient_sum = torch.zeros_like(x)
            for index in range(1, steps + 1):
                scaled = base + (x - base) * (index / steps)
                gradient_sum += input_gradient(scaled)
            attribution = (x - base) * gradient_sum / steps
    if frame_mask is not None:
        attribution *= frame_mask.to(attribution.dtype)[..., None]
    if was_training:
        probe.train()
    return attribution.detach(), selected.detach(), logits.detach()


def normalized_attribution_risk(attribution: Tensor, frame_mask: Tensor | None = None,
                                quantile: float = 0.95) -> Tensor:
    """Map absolute attribution to robust per-utterance risk in ``[0,1]``."""
    if attribution.ndim == 2:
        attribution = attribution[None]
    if not 0.5 <= quantile <= 1.0:
        raise ValueError("risk quantile must be between 0.5 and 1")
    risk = attribution.abs()
    if frame_mask is not None:
        if frame_mask.ndim == 1:
            frame_mask = frame_mask[None]
        risk *= frame_mask.to(risk.dtype)[..., None]
    normalized = torch.zeros_like(risk)
    for index in range(risk.shape[0]):
        values = risk[index]
        if frame_mask is not None:
            values = values[frame_mask[index]]
        scale = torch.quantile(values.flatten(), quantile) if values.numel() else risk.new_tensor(0.0)
        if float(scale) > 0:
            normalized[index] = (risk[index] / scale).clamp(0.0, 1.0)
    return normalized


def build_leakage_gates(attribution: Tensor, threshold: float = 0.5,
                        strength: float = 1.0,
                        preserve_patterns: Sequence[str] = (),
                        frame_mask: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """Build MPM and two-channel rhythm gates from attribution.

    The returned gates are ``[B,T]`` for MPM prosody and ``[B,T,2]`` for
    relative word duration/preceding pause. Phrase-position rhythm is never
    modified. Low-risk entries stay at one; high-risk entries are attenuated
    continuously down to ``1-strength``.
    """
    if not 0.0 <= threshold < 1.0:
        raise ValueError("threshold must be in [0,1)")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0,1]")
    unknown = set(preserve_patterns) - set(PATTERN_NAMES)
    if unknown:
        raise ValueError(f"unknown preserved patterns: {sorted(unknown)}")
    risk = normalized_attribution_risk(attribution, frame_mask)
    for name in preserve_patterns:
        risk[..., PATTERN_NAMES.index(name)] = 0.0

    def aggregate(names: Sequence[str]) -> Tensor:
        indices = [PATTERN_NAMES.index(name) for name in names]
        return risk[..., indices].amax(dim=-1)

    def gate(values: Tensor) -> Tensor:
        excess = ((values - threshold) / (1.0 - threshold)).clamp(0.0, 1.0)
        return 1.0 - strength * excess

    prosody_gate = gate(aggregate(PROSODY_PATTERN_NAMES))
    duration_gate = gate(aggregate(("word_duration",)))
    pause_gate = gate(aggregate(PAUSE_PATTERN_NAMES))
    rhythm_gate = torch.stack((duration_gate, pause_gate), dim=-1)
    return prosody_gate, rhythm_gate, risk


def apply_leakage_gates(prosody: Tensor, rhythm: Tensor | None,
                        prosody_gate: Tensor | None,
                        rhythm_gate: Tensor | None) -> tuple[Tensor, Tensor | None]:
    """Apply precomputed gates without changing sequence shapes."""
    if prosody_gate is not None:
        if prosody_gate.ndim == 1:
            prosody_gate = prosody_gate[None]
        if prosody_gate.shape != prosody.shape[:2]:
            raise ValueError("prosody_gate must be [B,T] and align with prosody")
        prosody = prosody * prosody_gate.to(prosody)[..., None]
    if rhythm_gate is not None:
        if rhythm is None:
            return prosody, rhythm
        if rhythm_gate.ndim == 2:
            rhythm_gate = rhythm_gate[None]
        if rhythm_gate.shape != (*rhythm.shape[:2], 2):
            raise ValueError("rhythm_gate must be [B,T,2]")
        if rhythm.shape[-1] < 2:
            raise ValueError("risk gating requires at least two rhythm channels")
        rhythm = rhythm.clone()
        rhythm[..., :2] *= rhythm_gate.to(rhythm)
    return prosody, rhythm


def leakage_configuration_identity(probe_path: str | Path, *, method: str,
                                   steps: int, threshold: float, strength: float,
                                   preserve_patterns: Sequence[str] = ()) -> str:
    """Stable ID used to keep gated training caches and inference consistent."""
    digest = hashlib.sha256()
    with Path(probe_path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    payload = json.dumps({
        "method": method, "steps": int(steps), "threshold": float(threshold),
        "strength": float(strength), "preserve_patterns": sorted(preserve_patterns),
    }, sort_keys=True, separators=(",", ":"))
    digest.update(payload.encode("utf-8"))
    return digest.hexdigest()


def save_leakage_probe(path: str | Path, probe: ProsodyLeakageProbe,
                       speakers: Sequence[str], extraction: dict,
                       metrics: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": asdict(probe.cfg), "model": probe.state_dict(),
        "speakers": list(speakers), "pattern_names": list(PATTERN_NAMES),
        "extraction": dict(extraction), "metrics": dict(metrics or {}),
    }, path)


def load_leakage_probe(path: str | Path, device: str | torch.device = "cpu") \
        -> tuple[ProsodyLeakageProbe, dict]:
    checkpoint = torch.load(path, map_location=device)
    if tuple(checkpoint.get("pattern_names", ())) != PATTERN_NAMES:
        raise ValueError("leakage probe pattern contract does not match this implementation")
    probe = ProsodyLeakageProbe(ProsodyLeakageProbeConfig(**checkpoint["config"])).to(device)
    probe.load_state_dict(checkpoint["model"])
    probe.eval()
    return probe, checkpoint


def pattern_importance(attribution: Tensor, frame_mask: Tensor | None = None) -> dict[str, float]:
    values = attribution.abs()
    if values.ndim == 2:
        values = values[None]
    if frame_mask is not None:
        if frame_mask.ndim == 1:
            frame_mask = frame_mask[None]
        values *= frame_mask.to(values.dtype)[..., None]
    totals = values.sum(dim=(0, 1))
    shares = totals / totals.sum().clamp_min(1e-12)
    return {name: float(shares[index].cpu()) for index, name in enumerate(PATTERN_NAMES)}


def top_risk_spans(frame_risk: Tensor, hop_seconds: float, threshold: float = 0.6,
                   limit: int = 5) -> list[dict[str, float | int]]:
    """Collapse a frame risk curve into ranked contiguous high-risk spans."""
    values = frame_risk.detach().float().cpu().flatten().numpy()
    active = values >= threshold
    spans: list[dict[str, float | int]] = []
    start = None
    for index in range(len(values) + 1):
        if index < len(values) and active[index] and start is None:
            start = index
        if start is not None and (index == len(values) or not active[index]):
            segment = values[start:index]
            spans.append({
                "start_frame": start, "end_frame": index,
                "start_seconds": round(start * hop_seconds, 4),
                "end_seconds": round(index * hop_seconds, 4),
                "mean_risk": float(segment.mean()), "max_risk": float(segment.max()),
            })
            start = None
    spans.sort(key=lambda item: (float(item["mean_risk"]), float(item["max_risk"])),
               reverse=True)
    return spans[:limit]
