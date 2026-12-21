"""Evaluate fixed-position watermarking after PCM16 serialization and re-reading."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from .audio import read_pcm16_mono, write_pcm16_mono
from .checkpoint import load_checkpoint
from .selection import manipulate_tokens, select_fixed_frames


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _snr_db(reference: torch.Tensor, test: torch.Tensor) -> float:
    signal_power = reference.square().sum().item()
    noise_power = (test - reference).square().sum().item()
    return 10.0 * math.log10(signal_power / max(noise_power, 1e-20))


def _predict_bits(model, log_magnitude, frames):
    logits = model.restorer(log_magnitude)[0, frames]
    probabilities = logits.sigmoid()
    bits = (logits > 0).to(torch.int64).tolist()
    confidence = torch.where(
        probabilities >= 0.5, probabilities, 1.0 - probabilities
    ).mean().item()
    return bits, float(confidence)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="val",
        help="Manifest split to evaluate; use test only after model selection",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--watermark", default="10110010")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not args.watermark or any(bit not in "01" for bit in args.watermark):
        raise ValueError("watermark must be a non-empty binary string")

    root = Path.cwd()
    checkpoint = Path(args.checkpoint)
    manifest = Path(args.manifest)
    output = Path(args.output)
    audio_dir = Path(args.audio_dir)
    model, metadata = load_checkpoint(checkpoint, args.device)
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        sources = [
            Path(row["path"]) if Path(row["path"]).is_absolute() else manifest.parent / row["path"]
            for row in csv.DictReader(handle)
            if row["split"] == args.split
        ]
    if not sources:
        raise RuntimeError(f"No {args.split} utterances found")

    desired = [int(bit) for bit in args.watermark]
    samples = []
    with torch.inference_mode():
        for source in sources:
            original = read_pcm16_mono(source, model.config.sample_rate).to(args.device)
            original_log, phase = model.stft(original.unsqueeze(0))
            original_tokens = model.encode(original_log)["indices"]
            frames = select_fixed_frames(
                original_tokens.shape[1], len(desired), args.seed
            )
            original_bits, original_confidence = _predict_bits(
                model, original_log, frames
            )
            changed_tokens = manipulate_tokens(
                model,
                original_tokens,
                frames,
                args.watermark,
                use_manipulator=bool(metadata["manipulator_trained"]),
            )
            mask = torch.zeros_like(original_tokens, dtype=torch.bool)
            mask[0, frames] = True
            reconstructed = model.decode_tokens(changed_tokens, original_log, mask)
            watermarked = model.stft.inverse(
                reconstructed, phase, original.numel()
            ).squeeze(0)
            destination = audio_dir / f"{source.parent.name}_{source.stem}.wav"
            write_pcm16_mono(destination, watermarked, model.config.sample_rate)
            disk = read_pcm16_mono(destination, model.config.sample_rate).to(args.device)
            if disk.numel() != original.numel():
                raise RuntimeError(f"PCM16 round-trip changed the audio length: {source}")

            disk_log, _ = model.stft(disk.unsqueeze(0))
            if disk_log.shape[1] != original_log.shape[1]:
                raise RuntimeError(f"Frame count changed after serialization: {source}")
            disk_tokens = model.encode(disk_log)["indices"]
            disk_bits, disk_confidence = _predict_bits(model, disk_log, frames)

            bit_rows = []
            for position, (frame, target) in enumerate(zip(frames, desired), start=1):
                original_token = int(original_tokens[0, frame])
                changed_token = int(changed_tokens[0, frame])
                disk_token = int(disk_tokens[0, frame])
                bit_rows.append(
                    {
                        "bit_position": position,
                        "frame_index": frame,
                        "target_bit": target,
                        "original_token_id": original_token,
                        "original_token_parity": original_token % 2,
                        "changed_token_id": changed_token,
                        "changed_token_parity": changed_token % 2,
                        "disk_reencoded_token_id": disk_token,
                        "disk_reencoded_parity": disk_token % 2,
                        "original_restorer_bit": original_bits[position - 1],
                        "watermarked_restorer_bit": disk_bits[position - 1],
                    }
                )

            samples.append(
                {
                    "source": _relative(source, root),
                    "watermarked_audio": _relative(destination, root),
                    "duration_sec": original.numel() / model.config.sample_rate,
                    "frame_count": original_tokens.shape[1],
                    "target_watermark": args.watermark,
                    "original_restorer_watermark": "".join(map(str, original_bits)),
                    "watermarked_restorer_watermark": "".join(map(str, disk_bits)),
                    "original_correct_bits": sum(
                        bit == target for bit, target in zip(original_bits, desired)
                    ),
                    "watermarked_correct_bits": sum(
                        bit == target for bit, target in zip(disk_bits, desired)
                    ),
                    "original_confidence": original_confidence,
                    "watermarked_confidence": disk_confidence,
                    "snr_db": _snr_db(original.cpu(), disk.cpu()),
                    "bits": bit_rows,
                }
            )
            print(
                json.dumps(
                    {
                        "source": samples[-1]["source"],
                        "original": samples[-1]["original_restorer_watermark"],
                        "watermarked": samples[-1]["watermarked_restorer_watermark"],
                        "correct_bits": samples[-1]["watermarked_correct_bits"],
                        "snr_db": samples[-1]["snr_db"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    all_bits = [bit for sample in samples for bit in sample["bits"]]
    required_changes = [
        bit for bit in all_bits if bit["original_token_parity"] != bit["target_bit"]
    ]
    bit_count = len(all_bits)
    original_correct = sum(sample["original_correct_bits"] for sample in samples)
    watermarked_correct = sum(sample["watermarked_correct_bits"] for sample in samples)
    result = {
        "evaluation_scope": f"{args.split}_fixed_position_pcm16_evaluation",
        "split": args.split,
        "checkpoint": _relative(checkpoint, root),
        "checkpoint_step": metadata.get("step"),
        "manipulator_trained": metadata["manipulator_trained"],
        "watermark": args.watermark,
        "bit_length": len(desired),
        "seed": args.seed,
        "position_mode": "fixed",
        "sample_count": len(samples),
        "bit_count": bit_count,
        "original_correct_bits": original_correct,
        "original_ber": (bit_count - original_correct) / bit_count,
        "watermarked_correct_bits": watermarked_correct,
        "watermarked_ber": (bit_count - watermarked_correct) / bit_count,
        "watermarked_exact_sample_count": sum(
            sample["watermarked_restorer_watermark"] == args.watermark
            for sample in samples
        ),
        "mean_original_confidence": sum(
            sample["original_confidence"] for sample in samples
        ) / len(samples),
        "mean_watermarked_confidence": sum(
            sample["watermarked_confidence"] for sample in samples
        ) / len(samples),
        "changed_token_parity_correct_count": sum(
            bit["changed_token_parity"] == bit["target_bit"] for bit in all_bits
        ),
        "disk_reencoded_parity_correct_count": sum(
            bit["disk_reencoded_parity"] == bit["target_bit"] for bit in all_bits
        ),
        "restorer_agrees_with_disk_reencoded_parity_count": sum(
            bit["watermarked_restorer_bit"] == bit["disk_reencoded_parity"]
            for bit in all_bits
        ),
        "required_token_change_count": len(required_changes),
        "required_change_survived_reconstruction_count": sum(
            bit["disk_reencoded_parity"] == bit["target_bit"] for bit in required_changes
        ),
        "mean_snr_db": sum(sample["snr_db"] for sample in samples) / len(samples),
        "min_snr_db": min(sample["snr_db"] for sample in samples),
        "max_snr_db": max(sample["snr_db"] for sample in samples),
        "samples": samples,
    }
    assert bit_count == len(samples) * len(desired)
    assert original_correct == sum(
        bit["original_restorer_bit"] == bit["target_bit"] for bit in all_bits
    )
    assert watermarked_correct == sum(
        bit["watermarked_restorer_bit"] == bit["target_bit"] for bit in all_bits
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nAggregate:")
    print(json.dumps({key: value for key, value in result.items() if key != "samples"}, indent=2))
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
