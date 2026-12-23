from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import get_type_hints

import yaml


@dataclass(frozen=True)
class STFTConfig:
    sample_rate: int = 48000
    n_fft: int = 1024
    hop_length: int = 512
    win_length: int = 1024
    target_dbfs: float = -24.0


@dataclass(frozen=True)
class EmbedderConfig:
    d_model: int = 576
    ffn_dim: int = 768
    num_heads: int = 6
    layers: int = 6
    kernel_size: int = 5
    attention_dim: int = 288
    conv_dim: int = 392
    mask_floor: float = 1e-5


@dataclass(frozen=True)
class DetectorConfig:
    channels: tuple[int, ...] = (32, 32, 64, 64, 128, 128, 128)
    window_frames: int = 12
    stride_frames: int = 12


@dataclass(frozen=True)
class TransformsConfig:
    count: int = 3
    probability: float = 0.25
    lowpass: float = 4000.0
    highpass: float = 500.0
    snr_min: float = 20.0
    snr_max: float = 35.0
    dropout: float = 0.001
    semitones: float = 1.0
    speed: float = 0.05
    gate_db: float = -40.0


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 73
    data_root: str | None = None
    noise_root: str | None = None
    rir_root: str | None = None
    synthetic: bool = False
    output: str = 'runs/t4'
    workers: int = 0
    micro_batch_size: int = 16
    grad_accum_steps: int = 4
    steps: int = 70000
    lr: float = 2e-4
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 1e-6
    spec_weight_start: float = 0.01
    spec_weight_end: float = 0.035
    spec_warmup_steps: int = 2000
    spec_ramp_steps: int = 8000
    clip_percentile: float = 10.0
    amp: bool = True
    validate_every: int = 500
    val_samples: int = 1024
    save_every: int = 1000


@dataclass(frozen=True)
class InferenceConfig:
    target_fpr: float = 0.01
    threshold: float | None = None
    key_id: int = 0


@dataclass(frozen=True)
class MaskMarkConfig:
    stft: STFTConfig = field(default_factory=STFTConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    transforms: TransformsConfig = field(default_factory=TransformsConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    def __post_init__(self) -> None:
        train, channel = self.training, self.transforms
        if train.workers < 0 or train.lr <= 0 or train.weight_decay < 0:
            raise ValueError('Invalid worker count or optimizer settings')
        if not (0 <= train.spec_weight_start < float('inf') and 0 <= train.spec_weight_end < float('inf')
                and train.spec_warmup_steps >= 0 and train.spec_ramp_steps > 0):
            raise ValueError('Invalid spectral weight schedule')
        if len(train.betas) != 2 or not all(0 <= beta < 1 for beta in train.betas):
            raise ValueError('Expected two NAdam betas in [0,1)')
        if not 0 < self.stft.hop_length < self.stft.win_length <= self.stft.n_fft or self.stft.sample_rate <= 0:
            raise ValueError('Invalid STFT dimensions or sample rate')
        if min(train.micro_batch_size, train.grad_accum_steps, train.steps,
               train.validate_every, train.val_samples, train.save_every) < 1:
            raise ValueError('Batch sizes, steps and intervals must be positive')
        if not (0 <= channel.probability <= 1 and 0 <= channel.count <= 8
                and 0 <= channel.speed < 1 and 0 <= channel.dropout <= 1
                and channel.snr_min <= channel.snr_max):
            raise ValueError('Invalid channel parameters')
        if not 0 < self.inference.target_fpr < 1 or not 0 <= self.inference.key_id < 64:
            raise ValueError('Invalid FPR or key ID')
        if self.inference.threshold is not None and not 0 <= self.inference.threshold <= 1:
            raise ValueError('Threshold must be in [0,1]')
        if len(self.detector.channels) != 7:
            raise ValueError('Detector requires seven layers')
        if min(self.embedder.num_heads, self.embedder.layers, self.embedder.d_model, self.embedder.ffn_dim,
               self.embedder.kernel_size, self.embedder.conv_dim, self.embedder.attention_dim,
               self.detector.window_frames, self.detector.stride_frames, *self.detector.channels) < 1 or self.embedder.mask_floor < 1e-5:
            raise ValueError('Invalid model dimensions or mask floor')
        if self.embedder.attention_dim % self.embedder.num_heads or self.embedder.kernel_size % 2 == 0:
            raise ValueError('Invalid attention width or even convolution kernel')


def load_config(path: str | Path) -> MaskMarkConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}
    return config_from_dict(raw)


def config_from_dict(raw: dict) -> MaskMarkConfig:
    sections = get_type_hints(MaskMarkConfig)
    if not isinstance(raw, dict) or raw.keys() - sections.keys():
        raise ValueError('Unexpected configuration section')
    parsed = {}
    for name, values in raw.items():
        if not isinstance(values, dict):
            raise ValueError(f'{name} must be a mapping')
        values = values.copy()
        for item in fields(sections[name]):
            if item.name in values and isinstance(item.default, tuple):
                values[item.name] = tuple(values[item.name])
        parsed[name] = sections[name](**values)
    return MaskMarkConfig(**parsed)
