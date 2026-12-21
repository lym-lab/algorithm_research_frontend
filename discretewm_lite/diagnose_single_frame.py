"""Isolate single-frame Decoder, STFT/iSTFT and PCM16 token-retention errors."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from .audio import read_pcm16_mono, write_pcm16_mono
from .checkpoint import load_checkpoint
from .selection import select_fixed_frames


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _snr_db(reference: torch.Tensor, test: torch.Tensor) -> float:
    signal_power = reference.square().sum().item()
    noise_power = (test - reference).square().sum().item()
    return 10.0 * math.log10(signal_power / max(noise_power, 1e-20))


def _run_case(model, original, original_log, phase, frame, replacement, audio_path):
    tokens = model.encode(original_log)["indices"]
    original_token = int(tokens[0, frame])
    desired_parity = int(replacement % 2)
    tokens[0, frame] = replacement
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    mask[0, frame] = True

    reconstructed = model.decode_tokens(tokens, original_log, mask)
    direct_tokens = model.encode(reconstructed)["indices"]
    direct_bit = int(model.restorer(reconstructed)[0, frame] > 0)
    waveform = model.stft.inverse(reconstructed, phase, original.numel()).squeeze(0)

    memory_log, _ = model.stft(waveform.unsqueeze(0))
    memory_tokens = model.encode(memory_log)["indices"]
    memory_bit = int(model.restorer(memory_log)[0, frame] > 0)
    write_pcm16_mono(audio_path, waveform, model.config.sample_rate)
    disk = read_pcm16_mono(audio_path, model.config.sample_rate).to(original.device)
    if disk.numel() != original.numel():
        raise RuntimeError("PCM16 round-trip changed the audio length")
    disk_log, _ = model.stft(disk.unsqueeze(0))
    disk_tokens = model.encode(disk_log)["indices"]
    disk_bit = int(model.restorer(disk_log)[0, frame] > 0)

    selected = (slice(None), frame)
    return {
        "original_token_id": original_token,
        "target_token_id": int(replacement),
        "target_parity": desired_parity,
        "direct_token_id": int(direct_tokens[selected][0]),
        "memory_roundtrip_token_id": int(memory_tokens[selected][0]),
        "disk_roundtrip_token_id": int(disk_tokens[selected][0]),
        "direct_restorer_bit": direct_bit,
        "memory_roundtrip_restorer_bit": memory_bit,
        "disk_roundtrip_restorer_bit": disk_bit,
        "direct_target_log_l1": float(
            (reconstructed[selected] - original_log[selected]).abs().mean()
        ),
        "memory_roundtrip_log_l1": float((memory_log - reconstructed).abs().mean()),
        "disk_roundtrip_log_l1": float((disk_log - reconstructed).abs().mean()),
        "snr_db": _snr_db(original.cpu(), disk.cpu()),
    }


def _case_summary(rows):
    count = len(rows)
    if not count:
        raise ValueError("No diagnostic cases")
    sums = {
        "case_count": count,
        "direct_exact_count": sum(r["direct_token_id"] == r["target_token_id"] for r in rows),
        "memory_exact_count": sum(
            r["memory_roundtrip_token_id"] == r["target_token_id"] for r in rows
        ),
        "disk_exact_count": sum(
            r["disk_roundtrip_token_id"] == r["target_token_id"] for r in rows
        ),
        "direct_parity_correct_count": sum(
            r["direct_token_id"] % 2 == r["target_parity"] for r in rows
        ),
        "memory_parity_correct_count": sum(
            r["memory_roundtrip_token_id"] % 2 == r["target_parity"] for r in rows
        ),
        "disk_parity_correct_count": sum(
            r["disk_roundtrip_token_id"] % 2 == r["target_parity"] for r in rows
        ),
        "direct_memory_same_token_count": sum(
            r["direct_token_id"] == r["memory_roundtrip_token_id"] for r in rows
        ),
        "memory_disk_same_token_count": sum(
            r["memory_roundtrip_token_id"] == r["disk_roundtrip_token_id"] for r in rows
        ),
        "disk_restorer_correct_count": sum(
            r["disk_roundtrip_restorer_bit"] == r["target_parity"] for r in rows
        ),
        "disk_restorer_agrees_reencoded_parity_count": sum(
            r["disk_roundtrip_restorer_bit"] == r["disk_roundtrip_token_id"] % 2
            for r in rows
        ),
    }
    for key in list(sums):
        if key != "case_count":
            sums[key.replace("_count", "_rate")] = sums[key] / count
    for key in (
        "direct_target_log_l1",
        "memory_roundtrip_log_l1",
        "disk_roundtrip_log_l1",
        "snr_db",
    ):
        sums[f"mean_{key}"] = sum(r[key] for r in rows) / count
    sums["min_snr_db"] = min(r["snr_db"] for r in rows)
    return sums


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/stage1.pt")
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--output", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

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
            if row["split"] == "val"
        ]
    if not sources:
        raise RuntimeError("No validation utterances found")

    samples = []
    with torch.inference_mode():
        for source in sources:
            original = read_pcm16_mono(source, model.config.sample_rate).to(args.device)
            original_log, phase = model.stft(original.unsqueeze(0))
            original_tokens = model.encode(original_log)["indices"]
            candidates = select_fixed_frames(original_tokens.shape[1], 8, args.seed)
            # Use a middle selected frame and reconstruct exactly one frame per pass.
            frame = candidates[len(candidates) // 2]
            original_token = int(original_tokens[0, frame])
            opposite = int(
                model.quantizer.nearest_with_parity(
                    original_tokens[:, frame], 1 - original_token % 2
                )[0]
            )
            unchanged = _run_case(
                model,
                original,
                original_log,
                phase,
                frame,
                original_token,
                audio_dir / f"{source.parent.name}_{source.stem}_unchanged.wav",
            )
            changed = _run_case(
                model,
                original,
                original_log,
                phase,
                frame,
                opposite,
                audio_dir / f"{source.parent.name}_{source.stem}_changed.wav",
            )
            samples.append(
                {
                    "source": _relative(source, root),
                    "frame_index": frame,
                    "unchanged": unchanged,
                    "changed": changed,
                }
            )
            print(
                json.dumps(
                    {
                        "source": samples[-1]["source"],
                        "frame": frame,
                        "unchanged_disk_exact": unchanged["disk_roundtrip_token_id"]
                        == unchanged["target_token_id"],
                        "changed_direct_parity": changed["direct_token_id"] % 2
                        == changed["target_parity"],
                        "changed_disk_parity": changed["disk_roundtrip_token_id"] % 2
                        == changed["target_parity"],
                    }
                ),
                flush=True,
            )

    unchanged_rows = [sample["unchanged"] for sample in samples]
    changed_rows = [sample["changed"] for sample in samples]
    result = {
        "evaluation_scope": "single_frame_validation_diagnostic_not_test",
        "checkpoint": str(checkpoint),
        "checkpoint_step": metadata.get("step"),
        "sample_count": len(samples),
        "masked_frames_per_pass": 1,
        "frame_selection": "middle_of_8_sha256_fixed_frames",
        "seed": args.seed,
        "unchanged": _case_summary(unchanged_rows),
        "changed": _case_summary(changed_rows),
        "samples": samples,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nUnchanged control:")
    print(json.dumps(result["unchanged"], indent=2))
    print("\nOpposite-parity replacement:")
    print(json.dumps(result["changed"], indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
