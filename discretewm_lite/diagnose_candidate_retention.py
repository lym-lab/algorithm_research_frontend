"""Scan all opposite-parity candidates at one fixed frame per validation clip.

The scan measures Decoder direct output only. It is a candidate-availability
diagnostic, not a watermark result; PCM16 and independent extraction are still
required before any candidate-selection method could be considered effective.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")

    root = Path.cwd()
    checkpoint = Path(args.checkpoint)
    manifest = Path(args.manifest)
    model, metadata = load_checkpoint(checkpoint, args.device)
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        sources = [
            Path(row["path"]) if Path(row["path"]).is_absolute() else manifest.parent / row["path"]
            for row in csv.DictReader(handle)
            if row["split"] == "val"
        ]
    if not sources:
        raise RuntimeError("No validation utterances found")

    samples = []
    with torch.inference_mode():
        for source in sources:
            waveform = read_pcm16_mono(source, model.config.sample_rate).to(args.device)
            original_log, _ = model.stft(waveform.unsqueeze(0))
            original_tokens = model.encode(original_log)["indices"]
            frames = select_fixed_frames(original_tokens.shape[1], 8, args.seed)
            frame = frames[len(frames) // 2]
            original_token = int(original_tokens[0, frame])
            target_parity = 1 - original_token % 2
            candidates = list(range(target_parity, model.config.num_codes, 2))
            rows = []
            for start in range(0, len(candidates), args.batch_size):
                batch_candidates = candidates[start : start + args.batch_size]
                count = len(batch_candidates)
                token_batch = original_tokens.repeat(count, 1)
                token_batch[:, frame] = torch.tensor(
                    batch_candidates, device=token_batch.device
                )
                mask = torch.zeros_like(token_batch, dtype=torch.bool)
                mask[:, frame] = True
                log_batch = original_log.repeat(count, 1, 1)
                reconstructed = model.decode_tokens(token_batch, log_batch, mask)
                output_tokens = model.encode(reconstructed)["indices"][:, frame]
                restorer_bits = (model.restorer(reconstructed)[:, frame] > 0).long()
                selected = (slice(None), frame)
                errors = (
                    reconstructed[selected] - original_log[0, frame].unsqueeze(0)
                ).abs().mean(dim=1)
                for candidate, output_token, restorer_bit, error in zip(
                    batch_candidates,
                    output_tokens.tolist(),
                    restorer_bits.tolist(),
                    errors.tolist(),
                ):
                    rows.append(
                        {
                            "candidate_token_id": int(candidate),
                            "output_token_id": int(output_token),
                            "output_parity": int(output_token) % 2,
                            "direct_parity_correct": int(output_token) % 2 == target_parity,
                            "direct_restorer_correct": int(restorer_bit) == target_parity,
                            "reconstruction_log_l1": float(error),
                        }
                    )

            joint = [
                row for row in rows
                if row["direct_parity_correct"] and row["direct_restorer_correct"]
            ]
            best_joint = min(joint, key=lambda row: row["reconstruction_log_l1"]) if joint else None
            sample = {
                "source": _relative(source, root),
                "frame_index": frame,
                "original_token_id": original_token,
                "target_parity": target_parity,
                "candidate_count": len(rows),
                "direct_parity_candidate_count": sum(
                    row["direct_parity_correct"] for row in rows
                ),
                "direct_restorer_candidate_count": sum(
                    row["direct_restorer_correct"] for row in rows
                ),
                "direct_joint_candidate_count": len(joint),
                "best_joint_candidate": best_joint,
                "candidates": rows,
            }
            samples.append(sample)
            print(
                json.dumps(
                    {key: value for key, value in sample.items() if key != "candidates"},
                    ensure_ascii=False,
                ),
                flush=True,
            )

    result = {
        "evaluation_scope": "direct_decoder_candidate_diagnostic_not_watermark_performance",
        "checkpoint": _relative(checkpoint, root),
        "checkpoint_step": metadata.get("step"),
        "sample_count": len(samples),
        "candidates_per_sample": model.config.num_codes // 2,
        "seed": args.seed,
        "samples_with_direct_parity_candidate": sum(
            sample["direct_parity_candidate_count"] > 0 for sample in samples
        ),
        "samples_with_direct_restorer_candidate": sum(
            sample["direct_restorer_candidate_count"] > 0 for sample in samples
        ),
        "samples_with_direct_joint_candidate": sum(
            sample["direct_joint_candidate_count"] > 0 for sample in samples
        ),
        "total_direct_parity_candidate_count": sum(
            sample["direct_parity_candidate_count"] for sample in samples
        ),
        "total_direct_joint_candidate_count": sum(
            sample["direct_joint_candidate_count"] for sample in samples
        ),
        "caution": (
            "Direct-output candidate availability does not establish PCM16 retention, "
            "independent extraction accuracy, audio quality, or paper equivalence."
        ),
        "samples": samples,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nAggregate:")
    print(json.dumps({key: value for key, value in result.items() if key != "samples"}, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
