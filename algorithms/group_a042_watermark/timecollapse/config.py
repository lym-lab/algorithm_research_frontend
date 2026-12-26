"""Validated, serializable experiment configuration."""

import math
from dataclasses import asdict, dataclass, field

ATTACKS = (
    "white_noise", "pink_noise", "lowpass", "highpass", "smoothing", "resample",
    "amplitude", "quantization", "dropout", "stft_mask", "median",
)


@dataclass
class ModelConfig:
    d_model: int = 128
    layers: int = 4
    heads: int = 4
    ff_dim: int = 512
    kernel_size: int = 15
    dropout: float = 0.1
    trunk: str = "conformer"
    slot_flags: bool = True
    evidence_residual: str = "none"


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 16
    learning_rate: float = 0.0003
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    positive_probability: float = 0.7
    partial_probability: float = 0.5
    presence_weight: float = 0.3
    auxiliary_weight: float = 0.3
    checkpoint_selection: str = "exact_then_ber_bce"
    validation_partial_probability: float = 0.5
    max_train_items: int | None = None
    max_val_items: int | None = None


@dataclass
class ExperimentConfig:
    backend: str = "wavmark"
    task: str = "single"
    seed: int = 42
    device: str = "auto"
    duration: int = 5
    slot_seconds: int = 2
    checkpoint: str | None = None
    attacks: list[str] = field(default_factory=lambda: list(ATTACKS))
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def messages(self) -> int:
        return 1 if self.task == "single" else 2

    @property
    def input_dim(self) -> int:
        return 34 + (3 if self.messages == 2 and self.model.slot_flags else 0)

    def validate(self):
        for name, value in {"duration": self.duration, "slot_seconds": self.slot_seconds,
                            "layers": self.model.layers, "heads": self.model.heads,
                            "d_model": self.model.d_model, "ff_dim": self.model.ff_dim,
                            "kernel_size": self.model.kernel_size, "epochs": self.train.epochs,
                            "batch_size": self.train.batch_size}.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        for name, value in {"dropout": self.model.dropout,
                            "learning_rate": self.train.learning_rate,
                            "weight_decay": self.train.weight_decay,
                            "grad_clip": self.train.grad_clip,
                            "positive_probability": self.train.positive_probability,
                            "partial_probability": self.train.partial_probability,
                            "validation_partial_probability": self.train.validation_partial_probability,
                            "presence_weight": self.train.presence_weight,
                            "auxiliary_weight": self.train.auxiliary_weight}.items():
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.backend not in ("wavmark", "synthetic"):
            raise ValueError("backend must be wavmark or synthetic")
        if self.task not in ("single", "multiplex"):
            raise ValueError("task must be single or multiplex")
        if self.duration < 1 or self.slot_seconds != 2:
            raise ValueError("positive integer duration and 2-second ABAB slots are required")
        if self.messages == 2 and (self.duration < 4 or self.duration % 2):
            raise ValueError("multiplex duration must contain complete A and B 2-second slots")
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be auto, cpu, or cuda")
        m, t = self.model, self.train
        if m.d_model < 4 or m.heads < 1 or m.d_model % m.heads or m.d_model % 2:
            raise ValueError("d_model must be even and divisible by heads")
        if m.layers < 1 or m.ff_dim < 1 or m.kernel_size < 1 or m.kernel_size % 2 != 1:
            raise ValueError("positive layers/ff_dim and an odd convolution kernel are required")
        if not 0 <= m.dropout < 1 or m.trunk not in ("conformer", "bigru"):
            raise ValueError("invalid dropout or trunk")
        if m.evidence_residual not in ("none", "uniform", "reliability"):
            raise ValueError("invalid evidence_residual mode")
        if t.epochs < 1 or t.batch_size < 1 or t.learning_rate <= 0:
            raise ValueError("epochs, batch_size, and learning_rate must be positive")
        if t.weight_decay < 0 or t.grad_clip <= 0:
            raise ValueError("invalid optimizer settings")
        if not 0 < t.positive_probability <= 1 or not 0 <= t.partial_probability <= 1:
            raise ValueError("invalid positive/partial probabilities")
        if t.checkpoint_selection not in ("exact", "exact_then_ber_bce"):
            raise ValueError("invalid checkpoint_selection")
        if not 0 <= t.validation_partial_probability <= 1:
            raise ValueError("validation_partial_probability must be in [0, 1]")
        if min(t.presence_weight, t.auxiliary_weight) < 0:
            raise ValueError("loss weights cannot be negative")
        for value in (t.max_train_items, t.max_val_items):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError("item limits must be positive")
        if len(set(self.attacks)) != len(self.attacks) or any(a not in ATTACKS for a in self.attacks):
            raise ValueError("unknown or duplicate attacks")
        if 0 < len(self.attacks) < 3:
            raise ValueError("provide at least 3 distinct attacks, or [] for clean-only training")
        return self

    def to_dict(self) -> dict:
        return asdict(self)


def from_dict(raw: dict) -> ExperimentConfig:
    raw = dict(raw)
    raw["model"] = ModelConfig(**raw.get("model", {}))
    raw["train"] = TrainConfig(**raw.get("train", {}))
    return ExperimentConfig(**raw).validate()
