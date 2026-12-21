"""Sweep Decoder token-vector gain on fixed real-audio validation frames.

For each gain, evaluate the nearest opposite-parity token and scan every
opposite-parity candidate. This read-only screen measures direct Decoder output;
it does not establish PCM16 retention, independent extraction, BER or audio quality.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from .audio import read_pcm16_mono
from .checkpoint import load_checkpoint
from .selection import select_fixed_frames


GAINS = (1.0, 2.0, 4.0, 8.0)


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


@torch.inference_mode()
def _decode_batch(model, token_ids, original_log, frame, gain):
    count = token_ids.shape[0]
    mask = torch.zeros_like(token_ids, dtype=torch.bool)
    mask[:, frame] = True
    log_batch = original_log.repeat(count, 1, 1)
    masked_log = log_batch.masked_fill(mask.unsqueeze(-1), 0.0)
    token_vectors = model.quantizer.embedding(token_ids) * gain
    prediction = model.decoder(token_vectors, masked_log)
    reconstructed = torch.where(mask.unsqueeze(-1), prediction, log_batch)
    output_tokens = model.encode(reconstructed)["indices"][:, frame]
    restorer_bits = (model.restorer(reconstructed)[:, frame] > 0).long()
    selected = (slice(None), frame)
    errors = (
        reconstructed[selected] - original_log[0, frame].unsqueeze(0)
    ).abs().mean(dim=1)
    return reconstructed, output_tokens, restorer_bits, errors


def _case(model, original_tokens, original_log, frame, replacement, gain):
    tokens = original_tokens.clone()
    tokens[0, frame] = replacement
    reconstructed, output_tokens, restorer_bits, errors = _decode_batch(
        model, tokens, original_log, frame, gain
    )
    original_prediction = None
    if replacement == int(original_tokens[0, frame]):
        original_prediction = reconstructed
    return {
        "target_token_id": int(replacement),
        "target_parity": int(replacement % 2),
        "output_token_id": int(output_tokens[0]),
        "output_parity": int(output_tokens[0]) % 2,
        "direct_exact": int(output_tokens[0]) == int(replacement),
        "direct_parity_correct": int(output_tokens[0]) % 2 == int(replacement % 2),
        "direct_restorer_correct": int(restorer_bits[0]) == int(replacement % 2),
        "reconstruction_log_l1": float(errors[0]),
        "selected_prediction": reconstructed[0, frame],
        "original_prediction": original_prediction,
    }


def _public_case(case):
    return {
        key: value
        for key, value in case.items()
        if key not in {"selected_prediction", "original_prediction"}
    }


def _mean(values):
    return sum(values) / len(values) if values else None


def _aggregate(samples, gain):
    rows = [sample["gains"][str(gain)] for sample in samples]
    candidates_per_sample = samples[0]["gains"][str(gain)]["candidate_count"]
    candidate_count = len(rows) * candidates_per_sample
    nearest = [row["nearest_replacement"] for row in rows]
    unchanged = [row["unchanged"] for row in rows]
    return {
        "gain": gain,
        "sample_count": len(rows),
        "unchanged_direct_exact_count": sum(row["direct_exact"] for row in unchanged),
        "unchanged_direct_parity_correct_count": sum(
            row["direct_parity_correct"] for row in unchanged
        ),
        "unchanged_direct_restorer_correct_count": sum(
            row["direct_restorer_correct"] for row in unchanged
        ),
        "unchanged_mean_reconstruction_log_l1": _mean(
            [row["reconstruction_log_l1"] for row in unchanged]
        ),
        "nearest_direct_exact_count": sum(row["direct_exact"] for row in nearest),
        "nearest_direct_parity_correct_count": sum(
            row["direct_parity_correct"] for row in nearest
        ),
        "nearest_direct_restorer_correct_count": sum(
            row["direct_restorer_correct"] for row in nearest
        ),
        "nearest_mean_reconstruction_log_l1": _mean(
            [row["reconstruction_log_l1"] for row in nearest]
        ),
        "mean_nearest_replacement_log_l1": _mean(
            [row["nearest_replacement_log_l1"] for row in rows]
        ),
        "candidate_count": candidate_count,
        "samples_with_direct_parity_candidate": sum(
            row["direct_parity_candidate_count"] > 0 for row in rows
        ),
        "samples_with_direct_restorer_candidate": sum(
            row["direct_restorer_candidate_count"] > 0 for row in rows
        ),
        "samples_with_direct_joint_candidate": sum(
            row["direct_joint_candidate_count"] > 0 for row in rows
        ),
        "total_direct_parity_candidate_count": sum(
            row["direct_parity_candidate_count"] for row in rows
        ),
        "total_direct_restorer_candidate_count": sum(
            row["direct_restorer_candidate_count"] for row in rows
        ),
        "total_direct_joint_candidate_count": sum(
            row["direct_joint_candidate_count"] for row in rows
        ),
        "mean_best_joint_reconstruction_log_l1": _mean(
            [
                row["best_joint_candidate"]["reconstruction_log_l1"]
                for row in rows
                if row["best_joint_candidate"] is not None
            ]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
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
            selected = select_fixed_frames(original_tokens.shape[1], 8, args.seed)
            frame = selected[len(selected) // 2]
            original_token = int(original_tokens[0, frame])
            target_parity = 1 - original_token % 2
            nearest = int(
                model.quantizer.nearest_with_parity(
                    original_tokens[:, frame], target_parity
                )[0]
            )
            candidates = list(range(target_parity, model.config.num_codes, 2))
            sample = {
                "source": _relative(source, root),
                "frame_index": frame,
                "original_token_id": original_token,
                "target_parity": target_parity,
                "nearest_opposite_token_id": nearest,
                "gains": {},
            }

            for gain in GAINS:
                unchanged = _case(
                    model, original_tokens, original_log, frame, original_token, gain
                )
                changed = _case(
                    model, original_tokens, original_log, frame, nearest, gain
                )
                replacement_l1 = float(
                    (
                        changed["selected_prediction"]
                        - unchanged["selected_prediction"]
                    ).abs().mean()
                )
                rows = []
                for start in range(0, len(candidates), args.batch_size):
                    batch_candidates = candidates[start : start + args.batch_size]
                    token_batch = original_tokens.repeat(len(batch_candidates), 1)
                    token_batch[:, frame] = torch.tensor(
                        batch_candidates, device=token_batch.device
                    )
                    _, output_tokens, restorer_bits, errors = _decode_batch(
                        model, token_batch, original_log, frame, gain
                    )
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
                                "direct_parity_correct": int(output_token) % 2
                                == target_parity,
                                "direct_restorer_correct": int(restorer_bit)
                                == target_parity,
                                "reconstruction_log_l1": float(error),
                            }
                        )
                joint = [
                    row
                    for row in rows
                    if row["direct_parity_correct"]
                    and row["direct_restorer_correct"]
                ]
                best_joint = (
                    min(joint, key=lambda row: row["reconstruction_log_l1"])
                    if joint
                    else None
                )
                sample["gains"][str(gain)] = {
                    "gain": gain,
                    "unchanged": _public_case(unchanged),
                    "nearest_replacement": _public_case(changed),
                    "nearest_replacement_log_l1": replacement_l1,
                    "candidate_count": len(rows),
                    "direct_parity_candidate_count": sum(
                        row["direct_parity_correct"] for row in rows
                    ),
                    "direct_restorer_candidate_count": sum(
                        row["direct_restorer_correct"] for row in rows
                    ),
                    "direct_joint_candidate_count": len(joint),
                    "best_joint_candidate": best_joint,
                }
            samples.append(sample)
            print(
                json.dumps(
                    {
                        "source": sample["source"],
                        "frame": frame,
                        "gains": {
                            gain: {
                                "nearest_parity": sample["gains"][str(gain)][
                                    "nearest_replacement"
                                ]["direct_parity_correct"],
                                "parity_candidates": sample["gains"][str(gain)][
                                    "direct_parity_candidate_count"
                                ],
                                "joint_candidates": sample["gains"][str(gain)][
                                    "direct_joint_candidate_count"
                                ],
                            }
                            for gain in GAINS
                        },
                    }
                ),
                flush=True,
            )

    result = {
        "evaluation_scope": "read_only_direct_decoder_token_gain_screen_not_performance",
        "label": args.label,
        "checkpoint": _relative(checkpoint, root),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_step": metadata.get("step"),
        "sample_count": len(samples),
        "gains": list(GAINS),
        "seed": args.seed,
        "frame_selection": "middle_of_8_sha256_fixed_frames",
        "token_replacement": "nearest opposite parity plus all 64 opposite-parity candidates",
        "gain_application": "Multiply every Decoder token vector; Encoder and all weights unchanged",
        "aggregate": {str(gain): _aggregate(samples, gain) for gain in GAINS},
        "samples": samples,
        "interpretation_boundary": (
            "Direct-output screening cannot establish PCM16 retention, independent "
            "watermark extraction, BER, SNR or paper-level performance. Any promising "
            "gain requires a subsequent full-audio check and controlled retraining."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\nAggregate:")
    print(json.dumps(result["aggregate"], indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
