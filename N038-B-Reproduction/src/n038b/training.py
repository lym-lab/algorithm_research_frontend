from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
import random
import time
from typing import Iterable

import numpy as np

from .models import build_model, require_torch
from .dbn import pretrain_dbn
from .metrics import classification_metrics
import psutil


@dataclass
class TrainingConfig:
    model: str = "dcnn"
    optimizer: str = "adam"
    payload_bits: int = 32
    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 0.001
    patience: int = 10
    seed: int = 3801
    device: str = "cpu"
    activation: str = "relu"
    eta: float = 0.5
    rbm_epochs: int = 5
    rbm_cd_steps: int = 1
    rbm_learning_rate: float = 0.001
    loss: str = "bce"
    min_epochs: int = 1
    sgd_momentum: float = 0.9
    data_role: str = "development_baseline_unless_frozen_external_protocol"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch, _ = require_torch()
    torch.manual_seed(seed)


def _input_statistics(loader, device):
    """Global feature mean/std from the training loader only, without consuming it.

    The A48 input layout is position-sensitive: per-position standardization
    removed useful tile-position means in the development check and was worse
    than one global affine transform. Using the training loader itself would
    advance its shuffle generator; a fresh sequential loader keeps the training
    order deterministic.
    """
    torch, _ = require_torch()
    dataset = getattr(loader, "dataset", None)
    if dataset is None:
        raise ValueError("input statistics require a map-style dataset")
    stats_loader = torch.utils.data.DataLoader(
        dataset, batch_size=loader.batch_size or 64, shuffle=False, num_workers=0
    )
    total = 0
    sum_x = 0.0
    sum_sq = 0.0
    for features, _labels in stats_loader:
        flat = features.to(device).flatten(1).to(dtype=torch.float64)
        sum_x += float(flat.sum())
        sum_sq += float(flat.square().sum())
        total += flat.numel()
    if total == 0:
        raise ValueError("cannot compute statistics from an empty loader")
    mean = sum_x / total
    variance = max(sum_sq / total - mean * mean, 0.0)
    return torch.tensor(mean, dtype=torch.float32, device=device), torch.tensor(variance ** 0.5, dtype=torch.float32, device=device)


def _optimizer(name, parameters, learning_rate, momentum=0.9):
    torch, _ = require_torch()
    key = name.lower()
    if key == "adam":
        return torch.optim.Adam(parameters, lr=learning_rate)
    if key == "sgd":
        return torch.optim.SGD(parameters, lr=learning_rate, momentum=momentum)
    raise ValueError("optimizer must be adam or sgd")


def train_model(train_loader, validation_loader, config: TrainingConfig, output_dir: str | Path) -> dict:
    torch, nn = require_torch()
    set_seed(config.seed)
    device = torch.device(config.device)
    if config.model.lower() == "a48":
        from .a48_torch import build_a48_model
        model = build_a48_model(seed=config.seed, activation=config.activation, eta=config.eta).to(device)
    else:
        model = build_model(config.model, config.payload_bits, activation=config.activation, eta=config.eta).to(device)
        if config.model in ('cnn','dcnn'):
            model.to(memory_format=torch.channels_last)
    if hasattr(model, "set_input_stats"):
        input_mean, input_std = _input_statistics(train_loader, device)
        model.set_input_stats(input_mean, input_std)
    optimizer = _optimizer(config.optimizer, model.parameters(), config.learning_rate, config.sgd_momentum)
    if config.loss not in ("bce", "mse") or not 1 <= config.min_epochs <= config.epochs:
        raise ValueError("Invalid loss or minimum epoch budget")
    def criterion(logits, labels):
        valid = labels >= 0
        if not valid.any():
            raise ValueError("All labels are masked")
        if config.loss == "mse":
            return (torch.sigmoid(logits)[valid] - labels[valid]).square().mean()
        return nn.functional.binary_cross_entropy_with_logits(logits[valid], labels[valid])
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    run_name = f"{config.model}_{config.optimizer}_{config.activation}_seed{config.seed}"
    checkpoint = destination / f"{run_name}.pt"
    if checkpoint.exists():
        raise FileExistsError(f"refusing to overwrite an existing run: {checkpoint}")
    history = []
    best_loss = float("inf")
    stale = 0
    start = time.perf_counter()
    pretraining = None
    if config.model.lower() in ("dbn", "dbn_v2"):
        pretraining = pretrain_dbn(model, train_loader, config.rbm_epochs,
                                  config.rbm_learning_rate, config.rbm_cd_steps, config.device)
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    for epoch in range(1, config.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        train_loss = 0.0
        train_items = 0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.float().to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss")
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * len(features)
            train_items += len(features)
            peak_rss = max(peak_rss, process.memory_info().rss)
        model.eval()
        validation_loss = 0.0
        validation_items = 0
        with torch.no_grad():
            for features, labels in validation_loader:
                features, labels = features.to(device), labels.float().to(device)
                loss = criterion(model(features), labels)
                validation_loss += float(loss) * len(features)
                validation_items += len(features)
        if train_items == 0 or validation_items == 0:
            raise ValueError("training and validation loaders must both be nonempty")
        row = {
            "epoch": epoch,
            "train_loss": train_loss / max(train_items, 1),
            "validation_loss": validation_loss / max(validation_items, 1),
            "epoch_seconds": time.perf_counter() - epoch_start,
            "elapsed_s": time.perf_counter() - start,
            "peak_MiB": max(peak_rss, process.memory_info().rss) / 2**20,
        }
        history.append(row)
        print(f"{run_name} epoch={epoch} train={row['train_loss']:.6f} validation={row['validation_loss']:.6f}", flush=True)
        if not np.isfinite(row["validation_loss"]):
            raise FloatingPointError("Non-finite selection loss")
        if row["validation_loss"] < best_loss:
            best_loss = row["validation_loss"]
            stale = 0
            torch.save({"model_state": model.state_dict(), "config": asdict(config), "epoch": epoch,
                        "pretraining": pretraining,
                        "model_version": ("a48-torch-selected-v1" if config.model == "a48"
                                          else "b-comparison-v3" if config.model in ("dnn_v2", "dbn_v2")
                                          else "b-comparison-v2")}, checkpoint)
        else:
            stale += 1
            if stale >= config.patience and epoch >= config.min_epochs:
                break
    result = {
        "config": asdict(config),
        "best_validation_loss": best_loss,
        "epochs_completed": len(history),
        "elapsed_seconds": time.perf_counter() - start,
        "checkpoint": str(checkpoint),
        "history": history,
        "pretraining": pretraining,
        "sampled_peak_rss_bytes": peak_rss,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "data_role": config.data_role,
    }
    (destination / f"{run_name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def evaluate_checkpoint(checkpoint_path, loader, device="cpu") -> dict:
    torch, _ = require_torch()
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = state["config"]
    model = build_model(config["model"], config["payload_bits"],
                        activation=config.get("activation", "relu"), eta=config.get("eta", 0.5)).to(device)
    model.load_state_dict(state["model_state"])
    model.eval()
    targets, probabilities = [], []
    elapsed = 0.0
    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            start = time.perf_counter()
            predicted = torch.sigmoid(model(features))
            elapsed += time.perf_counter() - start
            probabilities.append(predicted.cpu().numpy())
            targets.append(labels.numpy())
    if not targets:
        raise ValueError("evaluation loader is empty")
    truth = np.concatenate(targets)
    probs = np.concatenate(probabilities)
    valid = truth >= 0
    return {"checkpoint_epoch": state["epoch"], "sample_count": len(truth),
            "inference_seconds": elapsed, "seconds_per_sample": elapsed / len(truth),
            "valid_bits": int(valid.sum()),
            "metrics": classification_metrics(truth[valid], (probs[valid] >= 0.5).astype(np.uint8))}


def run_seeds(train_loader_factory, validation_loader_factory, base: TrainingConfig, seeds: Iterable[int], output_dir: str | Path) -> list[dict]:
    results = []
    for seed in seeds:
        config = TrainingConfig(**{**asdict(base), "seed": int(seed)})
        results.append(train_model(train_loader_factory(seed), validation_loader_factory(seed), config, output_dir))
    return results

