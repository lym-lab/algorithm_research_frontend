"""Stage 1: train VQ reconstruction, localization and parity restoration."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .attacks import random_attack
from .checkpoint import (
    load_training_state,
    restore_random_states,
    save_checkpoint,
    save_training_state,
)
from .config import ModelConfig
from .data import SpeechManifestDataset
from .losses import MultiResolutionSTFTLoss
from .models.blocks import random_frame_mask
from .models.model import DiscreteWMLite
from .training import (
    JsonlLogger,
    isolated_random_seed,
    read_training_config,
    resolve_device,
    seed_everything,
)


def random_opposite_parity_tokens(model, token_ids, mask, probability):
    """Replace a random subset of masked tokens with nearest opposite-parity codes."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError("manipulation_probability must be between 0 and 1")
    if mask.shape != token_ids.shape or mask.dtype != torch.bool:
        raise ValueError("mask must match token IDs and be boolean")
    flip = mask & (torch.rand(token_ids.shape, device=token_ids.device) < probability)
    manipulated = token_ids.clone()
    if not flip.any():
        return manipulated, flip

    with torch.no_grad():
        flat = token_ids.reshape(-1)
        vectors = model.quantizer.embedding(flat)
        candidates = model.quantizer.embedding.weight
        distances = (
            vectors.square().sum(dim=1, keepdim=True)
            - 2.0 * vectors @ candidates.t()
            + candidates.square().sum(dim=1).unsqueeze(0)
        )
        candidate_parity = torch.arange(
            model.config.num_codes, device=token_ids.device
        ) % 2
        desired_parity = 1 - flat % 2
        distances = distances.masked_fill(
            candidate_parity.unsqueeze(0) != desired_parity.unsqueeze(1), float("inf")
        )
        replacements = distances.argmin(dim=1)
        manipulated.reshape(-1)[flip.reshape(-1)] = replacements[flip.reshape(-1)]
    return manipulated, flip


def differentiable_token_cycle(
    model,
    reconstructed,
    token_ids,
    mask,
    temperature,
    freeze_encoder=False,
    objective="token",
):
    """Soft-VQ cycle loss for exact token IDs or only their parity."""
    if temperature <= 0.0:
        raise ValueError("token_cycle_temperature must be positive")
    if objective not in {"token", "parity"}:
        raise ValueError("token_cycle_objective must be 'token' or 'parity'")
    if freeze_encoder:
        parameters = tuple(model.encoder.parameters())
        requires_grad = [parameter.requires_grad for parameter in parameters]
        try:
            for parameter in parameters:
                parameter.requires_grad_(False)
            # The fixed Encoder still propagates gradients to the Decoder input.
            features = model.encoder(reconstructed)[mask]
        finally:
            for parameter, original in zip(parameters, requires_grad):
                parameter.requires_grad_(original)
    else:
        features = model.encoder(reconstructed)[mask]
    targets = token_ids[mask]
    # Do not let the cycle objective move code vectors and artificially reduce loss.
    candidates = model.quantizer.embedding.weight.detach()
    distances = (
        features.square().sum(dim=1, keepdim=True)
        - 2.0 * features @ candidates.t()
        + candidates.square().sum(dim=1).unsqueeze(0)
    )
    logits = -distances / temperature
    if objective == "token":
        loss = F.cross_entropy(logits, targets)
        accuracy = (logits.argmax(dim=1) == targets).float().mean()
    else:
        token_parity = torch.arange(
            model.config.num_codes, device=logits.device
        ) % 2
        even = torch.logsumexp(logits[:, token_parity == 0], dim=1)
        odd = torch.logsumexp(logits[:, token_parity == 1], dim=1)
        parity_logit = odd - even
        parity_targets = (targets % 2).float()
        loss = F.binary_cross_entropy_with_logits(parity_logit, parity_targets)
        accuracy = ((parity_logit > 0).long() == targets % 2).float().mean()
    return loss, accuracy


def parity_restoration_loss(logits, targets, mask, masked_weight=0.0):
    """BCE with an optional normalized emphasis on reconstructed frames.

    masked_weight=0 preserves the original all-frame BCE exactly. Otherwise,
    the unmasked and masked means have relative weights 1 and masked_weight.
    """
    if logits.shape != targets.shape or mask.shape != logits.shape:
        raise ValueError("Restorer logits, targets and mask must have matching shapes")
    if mask.dtype != torch.bool:
        raise ValueError("Restoration mask must be boolean")
    if masked_weight < 0.0:
        raise ValueError("masked_restoration_weight must be non-negative")
    zero = logits.new_zeros(())
    masked_loss = (
        F.binary_cross_entropy_with_logits(logits[mask], targets[mask])
        if mask.any() else zero
    )
    unmasked = ~mask
    unmasked_loss = (
        F.binary_cross_entropy_with_logits(logits[unmasked], targets[unmasked])
        if unmasked.any() else zero
    )
    if masked_weight == 0.0:
        total = F.binary_cross_entropy_with_logits(logits, targets)
    else:
        if not mask.any() or not unmasked.any():
            raise ValueError("Weighted restoration requires masked and unmasked frames")
        total = (unmasked_loss + masked_weight * masked_loss) / (1.0 + masked_weight)
    return total, unmasked_loss, masked_loss


def stage1_batch(
    model,
    batch,
    stft_loss,
    weights,
    attack=True,
    manipulation_probability=0.0,
    token_cycle_temperature=1.0,
    token_cycle_freeze_encoder=False,
    token_cycle_objective="token",
    masked_restoration_weight=0.0,
):
    waveform = batch["waveform"]
    config = model.config
    ratio = random.uniform(config.mask_ratio_min, config.mask_ratio_max)
    log_magnitude, phase = model.stft(waveform)
    mask = random_frame_mask(
        waveform.shape[0], log_magnitude.shape[1], ratio, waveform.device
    )
    encoded = model.encode(log_magnitude)
    token_ids = encoded["indices"]
    token_vectors = encoded["quantized"]
    if manipulation_probability > 0.0:
        token_ids, flipped = random_opposite_parity_tokens(
            model, token_ids, mask, manipulation_probability
        )
        # Keep straight-through features where possible, but actually replace the
        # code vectors on manipulated frames so the Decoder sees the new tokens.
        token_vectors = torch.where(
            flipped.unsqueeze(-1),
            model.quantizer.embedding(token_ids),
            token_vectors,
        )
    else:
        flipped = torch.zeros_like(mask)
    reconstructed = model.decode_tokens(token_ids, log_magnitude, mask, token_vectors)
    restored_waveform = model.stft.inverse(reconstructed, phase, waveform.shape[-1])
    attacked_waveform = random_attack(restored_waveform) if attack else restored_waveform
    restored_magnitude, _ = model.stft(attacked_waveform)
    localizer_logits = model.localizer(restored_magnitude)
    restorer_logits = model.restorer(restored_magnitude)

    spectral_reconstruction = F.l1_loss(reconstructed[mask], log_magnitude[mask])
    multiresolution = stft_loss(restored_waveform, waveform)
    localization = F.binary_cross_entropy_with_logits(localizer_logits, mask.float())
    parity_targets = (token_ids % 2).float()
    restoration, unmasked_restoration, masked_restoration = parity_restoration_loss(
        restorer_logits, parity_targets, mask, masked_restoration_weight
    )
    vq_loss = encoded["codebook_loss"] + encoded["commitment_loss"]
    if weights["token_cycle"] > 0.0:
        token_cycle, token_cycle_accuracy = differentiable_token_cycle(
            model,
            reconstructed,
            token_ids,
            mask,
            token_cycle_temperature,
            freeze_encoder=token_cycle_freeze_encoder,
            objective=token_cycle_objective,
        )
    else:
        token_cycle = torch.zeros((), device=waveform.device)
        token_cycle_accuracy = torch.zeros((), device=waveform.device)
    total = (
        weights["spectral"] * spectral_reconstruction
        + weights["multiresolution"] * multiresolution
        + weights["vq"] * vq_loss
        + weights["localization"] * localization
        + weights["restoration"] * restoration
        + weights["token_cycle"] * token_cycle
    )
    metrics = {
        "loss": total.detach(),
        "spectral_loss": spectral_reconstruction.detach(),
        "multiresolution_loss": multiresolution.detach(),
        "vq_loss": vq_loss.detach(),
        "localization_loss": localization.detach(),
        "restoration_loss": restoration.detach(),
        "unmasked_restoration_loss": unmasked_restoration.detach(),
        "masked_restoration_loss": masked_restoration.detach(),
        "token_cycle_loss": token_cycle.detach(),
        "token_cycle_accuracy": token_cycle_accuracy.detach(),
        "codebook_perplexity": encoded["perplexity"].detach(),
        "codebook_usage": encoded["usage"].detach(),
        "token_manipulation_fraction": flipped.float().mean().detach(),
        "localization_accuracy": ((localizer_logits > 0) == mask).float().mean().detach(),
        "restoration_accuracy": ((restorer_logits > 0).long() == parity_targets.long()).float().mean().detach(),
        "masked_restoration_accuracy": ((restorer_logits[mask] > 0).long() == parity_targets[mask].long()).float().mean().detach(),
    }
    return total, metrics


def float_metrics(metrics):
    return {key: float(value) for key, value in metrics.items()}


def evaluate(
    model,
    loader,
    device,
    stft_loss,
    weights,
    max_batches,
    manipulation_probability,
    token_cycle_temperature,
    token_cycle_freeze_encoder,
    token_cycle_objective,
    masked_restoration_weight,
    validation_seed=42,
):
    model.eval()
    sums, count = {}, 0
    try:
        with isolated_random_seed(validation_seed, device), torch.no_grad():
            for batch in loader:
                batch["waveform"] = batch["waveform"].to(device)
                _, metrics = stage1_batch(
                    model,
                    batch,
                    stft_loss,
                    weights,
                    attack=False,
                    manipulation_probability=manipulation_probability,
                    token_cycle_temperature=token_cycle_temperature,
                    token_cycle_freeze_encoder=token_cycle_freeze_encoder,
                    token_cycle_objective=token_cycle_objective,
                    masked_restoration_weight=masked_restoration_weight,
                )
                for key, value in metrics.items():
                    sums[key] = sums.get(key, 0.0) + float(value)
                count += 1
                if count >= max_batches:
                    break
    finally:
        model.train()
    if not count:
        raise ValueError("Validation loader produced no batches")
    return {key: value / count for key, value in sums.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/stage1.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Smoke-test override")
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume from stage1_train.pt; total steps remains the final target",
    )
    args = parser.parse_args()
    config = read_training_config(args.config)
    training = config["training"]
    data = config["data"]
    seed_everything(int(training.get("seed", 42)))
    device = resolve_device(args.device or training.get("device", "auto"))
    model = DiscreteWMLite(ModelConfig.from_dict(config.get("model"))).to(device)
    model.quantizer.configure_cvq(
        enabled=training.get("cvq_enabled", False),
        decay=float(training.get("cvq_decay", 0.99)),
        anchor=training.get("cvq_anchor", "closest"),
        epsilon=float(training.get("cvq_epsilon", 1e-3)),
    )
    model.train()
    stft_loss = MultiResolutionSTFTLoss(
        tuple(training.get("stft_sizes", [256, 128, 64]))
    ).to(device)
    weights = {
        "spectral": float(training.get("spectral_weight", 1.0)),
        "multiresolution": float(training.get("multiresolution_weight", 0.2)),
        "vq": float(training.get("vq_weight", 1.0)),
        "localization": float(training.get("localization_weight", 1.0)),
        "restoration": float(training.get("restoration_weight", 1.0)),
        "token_cycle": float(training.get("token_cycle_weight", 0.0)),
    }
    manipulation_probability = float(training.get("manipulation_probability", 0.0))
    token_cycle_temperature = float(training.get("token_cycle_temperature", 1.0))
    token_cycle_freeze_encoder = training.get("token_cycle_freeze_encoder", False)
    token_cycle_objective = training.get("token_cycle_objective", "token")
    masked_restoration_weight = float(training.get("masked_restoration_weight", 0.0))
    validation_seed = int(training.get("validation_seed", 42))
    if not 0.0 <= manipulation_probability <= 1.0:
        raise ValueError("manipulation_probability must be between 0 and 1")
    if token_cycle_temperature <= 0.0:
        raise ValueError("token_cycle_temperature must be positive")
    if not isinstance(token_cycle_freeze_encoder, bool):
        raise ValueError("token_cycle_freeze_encoder must be boolean")
    if token_cycle_objective not in {"token", "parity"}:
        raise ValueError("token_cycle_objective must be 'token' or 'parity'")
    if masked_restoration_weight < 0.0:
        raise ValueError("masked_restoration_weight must be non-negative")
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
        model.parameters(),
        lr=float(training.get("learning_rate", 2e-4)),
        betas=(0.9, 0.999),
        eps=1e-9,
    )
    output_dir = Path(training.get("output_dir", "results/model/stage1"))
    checkpoint_dir = Path(training.get("checkpoint_dir", "checkpoints"))
    logger = JsonlLogger(output_dir / "train.jsonl")
    total_steps = args.max_steps or int(training.get("steps", 1000))
    log_every = int(training.get("log_every", 10))
    eval_every = int(training.get("eval_every", 100))
    max_val_batches = int(training.get("max_val_batches", 10))
    best_loss = math.inf
    step = 0
    resume_path = None
    if args.resume:
        resume_path = Path(args.resume)
        resume = load_training_state(resume_path)
        if resume["stage"] != 1:
            raise ValueError("Stage 1 can only resume from a stage-1 training state")
        if ModelConfig.from_dict(resume["model_config"]) != model.config:
            raise ValueError("Resume model configuration does not match the YAML config")
        quantizer_state = resume["quantizer_state"]
        for key in ("cvq_enabled", "cvq_decay", "cvq_anchor", "cvq_epsilon"):
            if getattr(model.quantizer, key) != quantizer_state[key]:
                raise ValueError(f"Resume quantizer setting differs: {key}")
        model.load_state_dict(resume["model_state"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state"])
        model.quantizer.average_usage.copy_(
            quantizer_state["average_usage"].to(device)
        )
        step = int(resume["step"])
        best_loss = float(resume["best_validation_loss"])
        if step >= total_steps:
            raise ValueError(
                f"Resume step {step} already reached total target {total_steps}"
            )
        restore_random_states(resume, restore_cuda=device.type == "cuda")
    logger.log(
        event="start",
        device=str(device),
        train_samples=len(train_set),
        val_samples=len(val_set),
        total_steps=total_steps,
        initial_step=step,
        resume_from=str(resume_path) if resume_path else None,
        manipulation_probability=manipulation_probability,
        token_cycle_weight=weights["token_cycle"],
        token_cycle_temperature=token_cycle_temperature,
        token_cycle_freeze_encoder=token_cycle_freeze_encoder,
        token_cycle_objective=token_cycle_objective,
        masked_restoration_weight=masked_restoration_weight,
        validation_seed=validation_seed,
        cvq_enabled=model.quantizer.cvq_enabled,
        cvq_decay=model.quantizer.cvq_decay,
        cvq_anchor=model.quantizer.cvq_anchor,
        cvq_epsilon=model.quantizer.cvq_epsilon,
    )
    while step < total_steps:
        for batch in train_loader:
            step += 1
            batch["waveform"] = batch["waveform"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = stage1_batch(
                model,
                batch,
                stft_loss,
                weights,
                attack=True,
                manipulation_probability=manipulation_probability,
                token_cycle_temperature=token_cycle_temperature,
                token_cycle_freeze_encoder=token_cycle_freeze_encoder,
                token_cycle_objective=token_cycle_objective,
                masked_restoration_weight=masked_restoration_weight,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step % log_every == 0 or step == 1:
                logger.log(event="train", step=step, **float_metrics(metrics))
            if step % eval_every == 0 or step == total_steps:
                validation = evaluate(
                    model,
                    val_loader,
                    device,
                    stft_loss,
                    weights,
                    max_val_batches,
                    manipulation_probability,
                    token_cycle_temperature,
                    token_cycle_freeze_encoder,
                    token_cycle_objective,
                    masked_restoration_weight,
                    validation_seed,
                )
                logger.log(event="validation", step=step, **validation)
                save_checkpoint(
                    checkpoint_dir / "stage1_last.pt", model, stage=1, step=step,
                    manipulator_trained=False, metrics=validation,
                )
                if validation["loss"] < best_loss:
                    best_loss = validation["loss"]
                    save_checkpoint(
                        checkpoint_dir / "stage1.pt", model, stage=1, step=step,
                        manipulator_trained=False, metrics=validation,
                    )
                save_training_state(
                    checkpoint_dir / "stage1_train.pt",
                    model,
                    optimizer,
                    stage=1,
                    step=step,
                    best_validation_loss=best_loss,
                    extra={"config": str(args.config)},
                )
            if step >= total_steps:
                break
    logger.log(event="finished", step=step, best_validation_loss=best_loss)


if __name__ == "__main__":
    main()
