"""Measure Decoder sensitivity to token replacement with and without context.

This is a read-only validation diagnostic. The all-masked condition deliberately
exceeds the training mask range and must not be reported as model performance.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from .audio import read_pcm16_mono
from .checkpoint import load_checkpoint
from .selection import select_fixed_frames


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _run_condition(model, original_log, token_ids, frame, replacement, mask_all):
    original_tokens = token_ids.clone()
    changed_tokens = token_ids.clone()
    changed_tokens[0, frame] = replacement
    if mask_all:
        mask = torch.ones_like(token_ids, dtype=torch.bool)
    else:
        mask = torch.zeros_like(token_ids, dtype=torch.bool)
        mask[0, frame] = True

    original_reconstruction = model.decode_tokens(original_tokens, original_log, mask)
    changed_reconstruction = model.decode_tokens(changed_tokens, original_log, mask)
    original_output_token = int(model.encode(original_reconstruction)["indices"][0, frame])
    changed_output_token = int(model.encode(changed_reconstruction)["indices"][0, frame])
    selected = (0, frame)
    target = original_log[selected]
    original_prediction = original_reconstruction[selected]
    changed_prediction = changed_reconstruction[selected]
    replacement_log_l1 = float((changed_prediction - original_prediction).abs().mean())
    original_reconstruction_log_l1 = float((original_prediction - target).abs().mean())
    changed_reconstruction_log_l1 = float((changed_prediction - target).abs().mean())
    return {
        "original_output_token": original_output_token,
        "changed_output_token": changed_output_token,
        "unchanged_exact": original_output_token == int(token_ids[0, frame]),
        "changed_exact": changed_output_token == int(replacement),
        "unchanged_parity_correct": original_output_token % 2 == int(token_ids[0, frame]) % 2,
        "changed_parity_correct": changed_output_token % 2 == int(replacement) % 2,
        "changed_returns_original": changed_output_token == int(token_ids[0, frame]),
        "replacement_log_l1": replacement_log_l1,
        "original_reconstruction_log_l1": original_reconstruction_log_l1,
        "changed_reconstruction_log_l1": changed_reconstruction_log_l1,
        "relative_replacement_log_l1": replacement_log_l1
        / max(original_reconstruction_log_l1, 1e-12),
    }


def _summarize(rows):
    if not rows:
        raise ValueError("No Decoder sensitivity cases")
    count = len(rows)
    summary = {"case_count": count}
    for key in (
        "unchanged_exact",
        "changed_exact",
        "unchanged_parity_correct",
        "changed_parity_correct",
        "changed_returns_original",
    ):
        summary[f"{key}_count"] = sum(bool(row[key]) for row in rows)
        summary[f"{key}_rate"] = summary[f"{key}_count"] / count
    for key in (
        "replacement_log_l1",
        "original_reconstruction_log_l1",
        "changed_reconstruction_log_l1",
        "relative_replacement_log_l1",
    ):
        summary[f"mean_{key}"] = sum(float(row[key]) for row in rows) / count
    return summary


def _token_counts(model, sources, device):
    counts = torch.zeros(model.config.num_codes, dtype=torch.long)
    with torch.inference_mode():
        for source in sources:
            waveform = read_pcm16_mono(source, model.config.sample_rate).to(device)
            log_magnitude, _ = model.stft(waveform.unsqueeze(0))
            tokens = model.encode(log_magnitude)["indices"]
            counts += torch.bincount(
                tokens.detach().cpu().reshape(-1), minlength=model.config.num_codes
            )
    return counts


def _usage_summary(counts):
    total = int(counts.sum())
    if total <= 0:
        raise ValueError("Cannot measure codebook usage without frames")
    probabilities = counts.float() / total
    nonzero = probabilities > 0
    perplexity = torch.exp(
        -(probabilities[nonzero] * probabilities[nonzero].log()).sum()
    )
    return {
        "frame_count": total,
        "active_code_count": int(nonzero.sum()),
        "active_code_rate": float(nonzero.float().mean()),
        "perplexity": float(perplexity),
        "counts": [int(value) for value in counts],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/stage1.pt")
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path.cwd()
    checkpoint = Path(args.checkpoint)
    manifest = Path(args.manifest)
    model, metadata = load_checkpoint(checkpoint, args.device)
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    sources_by_split = {}
    for split in ("train", "val"):
        sources_by_split[split] = [
            Path(row["path"]) if Path(row["path"]).is_absolute() else manifest.parent / row["path"]
            for row in rows
            if row["split"] == split
        ]
    if not sources_by_split["train"] or not sources_by_split["val"]:
        raise RuntimeError("Both training and validation utterances are required")

    print("Measuring global training codebook usage...", flush=True)
    train_counts = _token_counts(model, sources_by_split["train"], args.device)
    val_counts = torch.zeros_like(train_counts)
    sources = sources_by_split["val"]
    samples = []
    with torch.inference_mode():
        for source in sources:
            waveform = read_pcm16_mono(source, model.config.sample_rate).to(args.device)
            original_log, _ = model.stft(waveform.unsqueeze(0))
            token_ids = model.encode(original_log)["indices"]
            val_counts += torch.bincount(
                token_ids.detach().cpu().reshape(-1), minlength=model.config.num_codes
            )
            candidates = select_fixed_frames(token_ids.shape[1], 8, args.seed)
            frame = candidates[len(candidates) // 2]
            original_token = int(token_ids[0, frame])
            replacement = int(
                model.quantizer.nearest_with_parity(
                    token_ids[:, frame], 1 - original_token % 2
                )[0]
            )
            embedding_l1 = float(
                (
                    model.quantizer.embedding(token_ids[:, frame])
                    - model.quantizer.embedding(token_ids[:, frame].new_tensor([replacement]))
                ).abs().mean()
            )
            row = {
                "source": _relative(source, root),
                "frame_index": frame,
                "original_token_id": original_token,
                "replacement_token_id": replacement,
                "original_token_train_count": int(train_counts[original_token]),
                "replacement_token_train_count": int(train_counts[replacement]),
                "token_embedding_l1": embedding_l1,
                "single_frame": _run_condition(
                    model, original_log, token_ids, frame, replacement, mask_all=False
                ),
                "all_masked": _run_condition(
                    model, original_log, token_ids, frame, replacement, mask_all=True
                ),
            }
            samples.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    result = {
        "evaluation_scope": "decoder_sensitivity_validation_diagnostic_not_test",
        "checkpoint": str(checkpoint),
        "checkpoint_step": metadata.get("step"),
        "sample_count": len(samples),
        "seed": args.seed,
        "frame_selection": "middle_of_8_sha256_fixed_frames",
        "single_frame": _summarize([row["single_frame"] for row in samples]),
        "all_masked": _summarize([row["all_masked"] for row in samples]),
        "mean_token_embedding_l1": sum(row["token_embedding_l1"] for row in samples)
        / len(samples),
        "replacement_train_active_count": sum(
            row["replacement_token_train_count"] > 0 for row in samples
        ),
        "codebook_usage": {
            "train": _usage_summary(train_counts),
            "val": _usage_summary(val_counts),
        },
        "all_masked_caution": (
            "All-masked decoding exceeds the training mask range 0.1-0.5; "
            "use it only to isolate token influence, not as a performance metric."
        ),
        "samples": samples,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nSingle-frame context:")
    print(json.dumps(result["single_frame"], indent=2))
    print("\nAll-masked token-only ablation:")
    print(json.dumps(result["all_masked"], indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
