"""Checkpoint serialization with model configuration and training provenance."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig
from .models.model import DiscreteWMLite


def save_checkpoint(
    path: str | Path,
    model: DiscreteWMLite,
    *,
    stage: int,
    step: int,
    manipulator_trained: bool,
    metrics: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "stage": stage,
        "step": step,
        "manipulator_trained": manipulator_trained,
        "metrics": metrics or {},
    }
    torch.save(payload, path)
    return path


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[DiscreteWMLite, dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Cannot load checkpoint {path}: {exc}") from exc
    required = {"model_config", "model_state", "stage", "manipulator_trained"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"Invalid checkpoint; missing keys: {sorted(missing)}")
    model = DiscreteWMLite(ModelConfig.from_dict(payload["model_config"]))
    try:
        model.load_state_dict(payload["model_state"], strict=True)
    except Exception as exc:
        raise ValueError(f"Checkpoint parameters do not match the model: {exc}") from exc
    model.to(device).eval()
    return model, payload


def save_training_state(
    path: str | Path,
    model: DiscreteWMLite,
    optimizer: torch.optim.Optimizer,
    *,
    stage: int,
    step: int,
    best_validation_loss: float,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Atomically save the additional state required to resume optimization."""
    if stage not in {1, 2}:
        raise ValueError("Training state stage must be 1 or 2")
    if step <= 0:
        raise ValueError("Training state step must be positive")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "stage": stage,
        "model_config": model.config.to_dict(),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": int(step),
        "best_validation_loss": float(best_validation_loss),
        "python_random_state": random.getstate(),
        "torch_random_state": torch.get_rng_state(),
        "cuda_random_state_all": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
        "quantizer_state": {
            "cvq_enabled": model.quantizer.cvq_enabled,
            "cvq_decay": model.quantizer.cvq_decay,
            "cvq_anchor": model.quantizer.cvq_anchor,
            "cvq_epsilon": model.quantizer.cvq_epsilon,
            "average_usage": model.quantizer.average_usage.detach().cpu(),
        },
        "extra": extra or {},
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return path


def load_training_state(path: str | Path) -> dict[str, Any]:
    """Read and validate a resumable training state without executing pickles."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Training state not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Cannot load training state {path}: {exc}") from exc
    required = {
        "stage",
        "model_config",
        "model_state",
        "optimizer_state",
        "step",
        "best_validation_loss",
        "python_random_state",
        "torch_random_state",
        "quantizer_state",
    }
    missing = required - set(payload)
    if missing:
        raise ValueError(f"Invalid training state; missing keys: {sorted(missing)}")
    if payload["stage"] not in {1, 2} or int(payload["step"]) <= 0:
        raise ValueError("Invalid training stage or step")
    return payload


def restore_random_states(
    payload: dict[str, Any], *, restore_cuda: bool = True
) -> None:
    """Restore RNG states; CPU resume can deliberately skip saved CUDA states."""
    random.setstate(payload["python_random_state"])
    torch.set_rng_state(payload["torch_random_state"].detach().cpu())
    cuda_states = payload.get("cuda_random_state_all") or []
    if restore_cuda and cuda_states:
        if not torch.cuda.is_available():
            raise RuntimeError("Checkpoint contains CUDA RNG states but CUDA is unavailable")
        torch.cuda.set_rng_state_all(cuda_states)
