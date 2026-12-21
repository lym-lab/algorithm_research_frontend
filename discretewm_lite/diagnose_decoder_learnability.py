"""Test whether the production MaskedDecoder can learn a token-spectrum mapping.

This synthetic diagnostic excludes audio, VQ, Localizer, Restorer and Manipulator.
It is a necessary-condition check, not watermark BER or paper-level performance.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .models.blocks import random_frame_mask
from .models.networks import MaskedDecoder
from .training import JsonlLogger, resolve_device, seed_everything


CONFIG = {
    "num_codes": 128,
    "codebook_dim": 32,
    "num_frequencies": 201,
    "frames": 24,
    "batch_size": 16,
    "hidden_dim": 64,
    "num_blocks": 3,
    "mask_ratio_min": 0.1,
    "mask_ratio_max": 0.5,
    "validation_mask_ratio": 0.3,
}


def _random_batch(generator: torch.Generator, device: torch.device):
    tokens = torch.randint(
        CONFIG["num_codes"],
        (CONFIG["batch_size"], CONFIG["frames"]),
        generator=generator,
        dtype=torch.long,
    ).to(device)
    return tokens


def _nearest_template_metrics(
    prediction: torch.Tensor,
    target_tokens: torch.Tensor,
    mask: torch.Tensor,
    templates: torch.Tensor,
):
    masked_prediction = prediction[mask]
    masked_tokens = target_tokens[mask]
    distances = torch.cdist(masked_prediction, templates)
    predicted_tokens = distances.argmin(dim=1)
    correct = int((predicted_tokens == masked_tokens).sum())
    count = int(masked_tokens.numel())
    if count == 0:
        raise RuntimeError("Validation mask selected no frames")
    return correct, count


@torch.no_grad()
def evaluate(
    decoder: MaskedDecoder,
    token_embedding: torch.Tensor,
    templates: torch.Tensor,
    tokens: torch.Tensor,
    mask: torch.Tensor,
):
    was_training = decoder.training
    decoder.eval()
    target = templates[tokens]
    masked_spectrogram = target.masked_fill(mask.unsqueeze(-1), 0.0)
    original_prediction = decoder(token_embedding[tokens], masked_spectrogram)

    replaced_tokens = (tokens + 1) % CONFIG["num_codes"]
    replaced_target = templates[replaced_tokens]
    replaced_prediction = decoder(token_embedding[replaced_tokens], masked_spectrogram)

    original_correct, count = _nearest_template_metrics(
        original_prediction, tokens, mask, templates
    )
    replaced_correct, replaced_count = _nearest_template_metrics(
        replaced_prediction, replaced_tokens, mask, templates
    )
    if count != replaced_count:
        raise RuntimeError("Original and replacement evaluation counts differ")

    metrics = {
        "original_masked_l1": float(
            F.l1_loss(original_prediction[mask], target[mask])
        ),
        "replaced_masked_l1": float(
            F.l1_loss(replaced_prediction[mask], replaced_target[mask])
        ),
        "original_template_accuracy": original_correct / count,
        "replaced_template_accuracy": replaced_correct / count,
        "original_correct": original_correct,
        "replaced_correct": replaced_correct,
        "masked_frame_count": count,
        "replacement_spectrogram_l1": float(
            (replaced_prediction[mask] - original_prediction[mask]).abs().mean()
        ),
    }
    if was_training:
        decoder.train()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default="results/model/decoder_learnability/summary.json"
    )
    parser.add_argument(
        "--log", default="results/model/decoder_learnability/train.jsonl"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--evaluation-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--accuracy-threshold", type=float, default=0.95)
    args = parser.parse_args()

    if args.steps <= 0:
        raise ValueError("steps must be positive")
    if args.learning_rate <= 0.0:
        raise ValueError("learning-rate must be positive")
    if args.evaluation_interval <= 0:
        raise ValueError("evaluation-interval must be positive")
    if not 0.0 <= args.accuracy_threshold <= 1.0:
        raise ValueError("accuracy-threshold must be in [0, 1]")

    device = resolve_device(args.device)
    seed_everything(args.seed)
    mapping_generator = torch.Generator().manual_seed(args.seed + 1)
    train_generator = torch.Generator().manual_seed(args.seed + 2)
    validation_generator = torch.Generator().manual_seed(args.seed + 3)

    token_embedding = torch.randn(
        CONFIG["num_codes"], CONFIG["codebook_dim"], generator=mapping_generator
    ).to(device)
    templates = torch.randn(
        CONFIG["num_codes"], CONFIG["num_frequencies"], generator=mapping_generator
    ).to(device)
    token_embedding.requires_grad_(False)
    templates.requires_grad_(False)

    decoder = MaskedDecoder(
        num_frequencies=CONFIG["num_frequencies"],
        hidden_dim=CONFIG["hidden_dim"],
        codebook_dim=CONFIG["codebook_dim"],
        num_blocks=CONFIG["num_blocks"],
    ).to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=args.learning_rate)

    validation_tokens = _random_batch(validation_generator, device)
    # fork_rng keeps creation of the fixed validation mask out of training RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed + 4)
        validation_mask = random_frame_mask(
            CONFIG["batch_size"],
            CONFIG["frames"],
            CONFIG["validation_mask_ratio"],
            torch.device("cpu"),
        ).to(device)

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Each invocation is an independent experiment, not an appended training run.
    log_path.write_text("", encoding="utf-8")
    logger = JsonlLogger(log_path)
    run_config = {
        **CONFIG,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "evaluation_interval": args.evaluation_interval,
        "optimizer": "Adam",
        "trainable_parameters": sum(
            parameter.numel() for parameter in decoder.parameters()
        ),
        "fixed_token_embedding": True,
        "fixed_spectral_templates": True,
        "replacement_rule": "(token + 1) % num_codes",
    }
    logger.log(
        event="start",
        scope="synthetic_decoder_learnability_only_not_watermark_performance",
        seed=args.seed,
        device=str(device),
        config=run_config,
    )

    evaluations = []
    initial_metrics = evaluate(
        decoder, token_embedding, templates, validation_tokens, validation_mask
    )
    evaluations.append({"step": 0, **initial_metrics})
    logger.log(event="evaluation", step=0, metrics=initial_metrics)

    latest_loss = None
    decoder.train()
    for step in range(1, args.steps + 1):
        tokens = _random_batch(train_generator, device)
        target = templates[tokens]
        ratio = random.uniform(
            CONFIG["mask_ratio_min"], CONFIG["mask_ratio_max"]
        )
        mask = random_frame_mask(
            CONFIG["batch_size"], CONFIG["frames"], ratio, device
        )
        masked_spectrogram = target.masked_fill(mask.unsqueeze(-1), 0.0)
        prediction = decoder(token_embedding[tokens], masked_spectrogram)
        loss = F.l1_loss(prediction[mask], target[mask])

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        latest_loss = float(loss.detach())

        if step % args.evaluation_interval == 0 or step == args.steps:
            metrics = evaluate(
                decoder, token_embedding, templates, validation_tokens, validation_mask
            )
            evaluations.append({"step": step, **metrics})
            logger.log(
                event="evaluation",
                step=step,
                train_masked_l1=latest_loss,
                metrics=metrics,
            )

    final_metrics = evaluations[-1]
    final_metrics = {
        key: value for key, value in final_metrics.items() if key != "step"
    }
    passed = (
        final_metrics["original_template_accuracy"] >= args.accuracy_threshold
        and final_metrics["replaced_template_accuracy"] >= args.accuracy_threshold
    )
    result = {
        "scope": "synthetic_decoder_learnability_only_not_watermark_performance",
        "description": (
            "Only the production MaskedDecoder is trained on a fixed synthetic "
            "token-to-spectrogram mapping. No audio, VQ Encoder, Restorer, "
            "Localizer, Manipulator or formal checkpoint is used or changed."
        ),
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "config": run_config,
        "acceptance": {
            "metric": "masked-frame nearest-template exact accuracy",
            "threshold": args.accuracy_threshold,
            "requires": [
                "original_template_accuracy",
                "replaced_template_accuracy",
            ],
        },
        "initial_metrics": initial_metrics,
        "final_train_masked_l1": latest_loss,
        "final_metrics": final_metrics,
        "passed": passed,
        "evaluations": evaluations,
        "formal_checkpoint_saved": False,
        "interpretation_boundary": (
            "Passing only establishes synthetic Decoder learnability. It does not "
            "establish real-audio reconstruction, watermark recovery, BER or "
            "paper-level performance."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logger.log(event="finished", step=args.steps, passed=passed, output=str(output))
    print(json.dumps({"final_metrics": final_metrics, "passed": passed}, indent=2))


if __name__ == "__main__":
    main()
