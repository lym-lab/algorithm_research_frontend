"""Trace actual Stage-2 token choices through Decoder, PCM16 and Restorer on val."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import torch

from .audio import read_pcm16_mono, write_pcm16_mono
from .checkpoint import load_checkpoint
from .diagnose_decoder_sensitivity import _token_counts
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


def _bits(model, log_magnitude, frames):
    logits = model.restorer(log_magnitude)[0, frames]
    return (logits > 0).to(torch.int64).tolist()


def _summarize(bits):
    required = [row for row in bits if row["required_change"]]

    def counts(rows, prefix=""):
        count = len(rows)
        if not count:
            return {"case_count": 0}
        result = {"case_count": count}
        measurements = {
            "direct_exact": lambda r: r["direct_token_id"] == r["changed_token_id"],
            "memory_exact": lambda r: r["memory_token_id"] == r["changed_token_id"],
            "disk_exact": lambda r: r["disk_token_id"] == r["changed_token_id"],
            "direct_parity_correct": lambda r: r["direct_token_id"] % 2 == r["target_bit"],
            "memory_parity_correct": lambda r: r["memory_token_id"] % 2 == r["target_bit"],
            "disk_parity_correct": lambda r: r["disk_token_id"] % 2 == r["target_bit"],
            "direct_restorer_correct": lambda r: r["direct_restorer_bit"] == r["target_bit"],
            "memory_restorer_correct": lambda r: r["memory_restorer_bit"] == r["target_bit"],
            "disk_restorer_correct": lambda r: r["disk_restorer_bit"] == r["target_bit"],
            "disk_restorer_agrees_reencoded": lambda r: (
                r["disk_restorer_bit"] == r["disk_token_id"] % 2
            ),
            "direct_returns_original": lambda r: r["direct_token_id"] == r["original_token_id"],
            "disk_returns_original": lambda r: r["disk_token_id"] == r["original_token_id"],
            "direct_memory_same_token": lambda r: r["direct_token_id"] == r["memory_token_id"],
            "memory_disk_same_token": lambda r: r["memory_token_id"] == r["disk_token_id"],
            "selected_token_train_active": lambda r: r["changed_token_train_count"] > 0,
        }
        for name, predicate in measurements.items():
            correct = sum(bool(predicate(row)) for row in rows)
            result[f"{prefix}{name}_count"] = correct
            result[f"{prefix}{name}_rate"] = correct / count
        return result

    result = {"all_bits": counts(bits), "required_changes": counts(required, "required_")}
    for group_name, rows in (("all_bits", bits), ("required_changes", required)):
        if rows:
            result[group_name]["mean_changed_token_train_count"] = statistics.mean(
                row["changed_token_train_count"] for row in rows
            )
            result[group_name]["mean_manipulator_selected_probability"] = statistics.mean(
                row["manipulator_selected_probability"] for row in rows
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", default="data/libritts_60min/manifest.csv")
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
    model, metadata = load_checkpoint(checkpoint, args.device)
    if not metadata["manipulator_trained"]:
        raise ValueError("This diagnostic requires a Stage-2 checkpoint")
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        manifest_rows = list(csv.DictReader(handle))

    def sources(split):
        return [
            Path(row["path"]) if Path(row["path"]).is_absolute() else manifest.parent / row["path"]
            for row in manifest_rows
            if row["split"] == split
        ]

    train_sources, val_sources = sources("train"), sources("val")
    if not train_sources or not val_sources:
        raise RuntimeError("Both train and val utterances are required")
    print("Measuring training Token counts...", flush=True)
    train_counts = _token_counts(model, train_sources, args.device)
    desired = [int(bit) for bit in args.watermark]
    samples = []
    with torch.inference_mode():
        for source in val_sources:
            original = read_pcm16_mono(source, model.config.sample_rate).to(args.device)
            original_log, phase = model.stft(original.unsqueeze(0))
            original_tokens = model.encode(original_log)["indices"]
            frames = select_fixed_frames(original_tokens.shape[1], len(desired), args.seed)
            changed_tokens = manipulate_tokens(
                model, original_tokens, frames, args.watermark, use_manipulator=True
            )
            mask = torch.zeros_like(original_tokens, dtype=torch.bool)
            mask[0, frames] = True
            logits = model.manipulator(original_tokens, mask)[0, frames]
            candidates = torch.arange(model.config.num_codes, device=logits.device)
            parity = candidates.unsqueeze(0) % 2 == torch.tensor(
                desired, device=logits.device
            ).unsqueeze(1)
            probabilities = logits.masked_fill(
                ~parity, torch.finfo(logits.dtype).min
            ).softmax(dim=-1)

            reconstructed = model.decode_tokens(changed_tokens, original_log, mask)
            direct_tokens = model.encode(reconstructed)["indices"]
            direct_bits = _bits(model, reconstructed, frames)
            waveform = model.stft.inverse(
                reconstructed, phase, original.numel()
            ).squeeze(0)
            memory_log, _ = model.stft(waveform.unsqueeze(0))
            memory_tokens = model.encode(memory_log)["indices"]
            memory_bits = _bits(model, memory_log, frames)
            destination = Path(args.audio_dir) / f"{source.parent.name}_{source.stem}.wav"
            write_pcm16_mono(destination, waveform, model.config.sample_rate)
            disk = read_pcm16_mono(destination, model.config.sample_rate).to(args.device)
            disk_log, _ = model.stft(disk.unsqueeze(0))
            disk_tokens = model.encode(disk_log)["indices"]
            disk_bits = _bits(model, disk_log, frames)

            bit_rows = []
            for position, (frame, target) in enumerate(zip(frames, desired)):
                original_token = int(original_tokens[0, frame])
                changed_token = int(changed_tokens[0, frame])
                bit_rows.append(
                    {
                        "bit_position": position + 1,
                        "frame_index": frame,
                        "target_bit": target,
                        "required_change": original_token % 2 != target,
                        "original_token_id": original_token,
                        "original_token_train_count": int(train_counts[original_token]),
                        "changed_token_id": changed_token,
                        "changed_token_train_count": int(train_counts[changed_token]),
                        "manipulator_selected_probability": float(
                            probabilities[position, changed_token]
                        ),
                        "direct_token_id": int(direct_tokens[0, frame]),
                        "memory_token_id": int(memory_tokens[0, frame]),
                        "disk_token_id": int(disk_tokens[0, frame]),
                        "direct_restorer_bit": direct_bits[position],
                        "memory_restorer_bit": memory_bits[position],
                        "disk_restorer_bit": disk_bits[position],
                    }
                )
            samples.append(
                {
                    "source": _relative(source, root),
                    "watermarked_audio": _relative(destination, root),
                    "snr_db": _snr_db(original.cpu(), disk.cpu()),
                    "bits": bit_rows,
                }
            )
            print(json.dumps({"source": samples[-1]["source"], "snr_db": samples[-1]["snr_db"]}), flush=True)

    bits = [row for sample in samples for row in sample["bits"]]
    result = {
        "evaluation_scope": "actual_stage2_val_direct_memory_pcm16_diagnostic",
        "checkpoint": _relative(checkpoint, root),
        "checkpoint_step": metadata.get("step"),
        "split": "val",
        "sample_count": len(samples),
        "bit_count": len(bits),
        "watermark": args.watermark,
        "seed": args.seed,
        "masked_frames_per_sample": len(frames),
        "summary": _summarize(bits),
        "mean_snr_db": statistics.mean(sample["snr_db"] for sample in samples),
        "min_snr_db": min(sample["snr_db"] for sample in samples),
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
