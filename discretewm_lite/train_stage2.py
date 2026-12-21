"""Stage 2: freeze stage 1 and train masked-token Manipulator prediction."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .checkpoint import (
    load_checkpoint,
    load_training_state,
    restore_random_states,
    save_checkpoint,
    save_training_state,
)
from .config import ModelConfig
from .data import SpeechManifestDataset
from .models.blocks import random_frame_mask
from .training import (
    JsonlLogger,
    isolated_random_seed,
    read_training_config,
    resolve_device,
    seed_everything,
)


def stage2_batch(model, waveform):
    with torch.no_grad():
        log_magnitude, _ = model.stft(waveform)
        token_ids = model.encode(log_magnitude)["indices"]
    ratio = random.uniform(model.config.mask_ratio_min, model.config.mask_ratio_max)
    mask = random_frame_mask(waveform.shape[0], token_ids.shape[1], ratio, waveform.device)
    logits = model.manipulator(token_ids, mask)
    loss = F.cross_entropy(logits[mask], token_ids[mask])
    predictions = logits[mask].argmax(dim=-1)
    return loss, {
        "loss": float(loss.detach()),
        "masked_token_accuracy": float((predictions == token_ids[mask]).float().mean()),
        "masked_token_perplexity": float(loss.detach().exp()),
    }


def evaluate(model, loader, device, max_batches, validation_seed=42):
    model.eval()
    sums, count = {}, 0
    try:
        with isolated_random_seed(validation_seed, device), torch.no_grad():
            for batch in loader:
                _, metrics = stage2_batch(model, batch["waveform"].to(device))
                for key, value in metrics.items():
                    sums[key] = sums.get(key, 0.0) + value
                count += 1
                if count >= max_batches:
                    break
    finally:
        model.manipulator.train()
    if not count:
        raise ValueError("Validation loader produced no batches")
    return {key: value / count for key, value in sums.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stage2.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Smoke-test override")
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume from stage2_train.pt; total steps remains the final target",
    )
    args = parser.parse_args()
    config = read_training_config(args.config)
    training, data = config["training"], config["data"]
    seed_everything(int(training.get("seed", 42)))
    device = resolve_device(args.device or training.get("device", "auto"))
    model, metadata = load_checkpoint(training["stage1_checkpoint"], device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.manipulator.parameters():
        parameter.requires_grad_(True)
    model.manipulator.train()
    common_dataset = {
        "manifest_path": data["manifest"],
        "segment_seconds": float(data.get("segment_seconds", 1.0)),
        "sample_rate": model.config.sample_rate,
    }
    train_set = SpeechManifestDataset(
        split="train", random_crop=True, **common_dataset
    )
    val_set = SpeechManifestDataset(
        split="val", random_crop=False, **common_dataset
    )
    loader_args = {
        "batch_size": int(training.get("batch_size", 2)),
        "num_workers": int(training.get("num_workers", 0)),
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    optimizer = torch.optim.Adam(
        model.manipulator.parameters(),
        lr=float(training.get("learning_rate", 2e-4)),
        betas=(0.9, 0.999), eps=1e-9,
    )
    output_dir = Path(training.get("output_dir", "results/model/stage2"))
    checkpoint_dir = Path(training.get("checkpoint_dir", "checkpoints"))
    logger = JsonlLogger(output_dir / "train.jsonl")
    total_steps = args.max_steps or int(training.get("steps", 1000))
    log_every = int(training.get("log_every", 10))
    eval_every = int(training.get("eval_every", 100))
    max_val_batches = int(training.get("max_val_batches", 10))
    validation_seed = int(training.get("validation_seed", 42))
    best_loss = math.inf
    step = 0
    resume_path = None
    if args.resume:
        resume_path = Path(args.resume)
        resume = load_training_state(resume_path)
        if resume["stage"] != 2:
            raise ValueError("Stage 2 can only resume from a stage-2 training state")
        if ModelConfig.from_dict(resume["model_config"]) != model.config:
            raise ValueError("Resume model configuration does not match stage 1")
        previous_stage1_step = resume.get("extra", {}).get("stage1_checkpoint_step")
        if (
            previous_stage1_step is not None
            and previous_stage1_step != metadata.get("step")
        ):
            raise ValueError("Resume state belongs to a different stage-1 checkpoint")
        model.load_state_dict(resume["model_state"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state"])
        step = int(resume["step"])
        best_loss = float(resume["best_validation_loss"])
        if step >= total_steps:
            raise ValueError(
                f"Resume step {step} already reached total target {total_steps}"
            )
        restore_random_states(resume, restore_cuda=device.type == "cuda")
        model.manipulator.train()
    logger.log(
        event="start",
        stage1_step=metadata.get("step"),
        device=str(device),
        total_steps=total_steps,
        initial_step=step,
        resume_from=str(resume_path) if resume_path else None,
        validation_seed=validation_seed,
    )
    while step < total_steps:
        for batch in train_loader:
            step += 1
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = stage2_batch(model, batch["waveform"].to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.manipulator.parameters(), 1.0)
            optimizer.step()
            if step % log_every == 0 or step == 1:
                logger.log(event="train", step=step, **metrics)
            if step % eval_every == 0 or step == total_steps:
                validation = evaluate(
                    model, val_loader, device, max_val_batches, validation_seed
                )
                logger.log(event="validation", step=step, **validation)
                save_checkpoint(
                    checkpoint_dir / "stage2_last.pt", model, stage=2, step=step,
                    manipulator_trained=True, metrics=validation,
                )
                if validation["loss"] < best_loss:
                    best_loss = validation["loss"]
                    save_checkpoint(
                        checkpoint_dir / "stage2.pt", model, stage=2, step=step,
                        manipulator_trained=True, metrics=validation,
                    )
                save_training_state(
                    checkpoint_dir / "stage2_train.pt",
                    model,
                    optimizer,
                    stage=2,
                    step=step,
                    best_validation_loss=best_loss,
                    extra={
                        "config": str(args.config),
                        "stage1_checkpoint": str(training["stage1_checkpoint"]),
                        "stage1_checkpoint_step": metadata.get("step"),
                    },
                )
            if step >= total_steps:
                break
    logger.log(event="finished", step=step, best_validation_loss=best_loss)


if __name__ == "__main__":
    main()
