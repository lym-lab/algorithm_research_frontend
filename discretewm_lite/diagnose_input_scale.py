"""Measure real-audio spectral and token scales without changing a checkpoint.

The diagnostic also separates the two contributions to the MaskedDecoder input
projection. Aggregate scale measurements are diagnostic evidence, not a training
result or proof that any particular rescaling will improve watermark recovery.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .audio import read_pcm16_mono
from .checkpoint import load_checkpoint
from .models.blocks import random_frame_mask
from .training import seed_everything


class TensorStatistics:
    """Numerically stable enough aggregate moments for float32 model tensors."""

    def __init__(self):
        self.count = 0
        self.sum = 0.0
        self.square_sum = 0.0
        self.absolute_sum = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf

    def update(self, values: torch.Tensor) -> None:
        values = values.detach().to(device="cpu", dtype=torch.float64)
        if values.numel() == 0:
            raise ValueError("Cannot aggregate an empty tensor")
        self.count += values.numel()
        self.sum += float(values.sum())
        self.square_sum += float(values.square().sum())
        self.absolute_sum += float(values.abs().sum())
        self.minimum = min(self.minimum, float(values.min()))
        self.maximum = max(self.maximum, float(values.max()))

    def summary(self) -> dict[str, float | int]:
        if self.count == 0:
            raise ValueError("No values were aggregated")
        mean = self.sum / self.count
        mean_square = self.square_sum / self.count
        variance = max(0.0, mean_square - mean * mean)
        return {
            "element_count": self.count,
            "mean": mean,
            "std": math.sqrt(variance),
            "rms": math.sqrt(mean_square),
            "absolute_mean": self.absolute_sum / self.count,
            "min": self.minimum,
            "max": self.maximum,
        }


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator != 0.0 else None


def _projection_contributions(model, token_vectors, masked_spectrogram):
    """Return exact linear components before input-projection bias is added."""
    weight = model.decoder.input_projection.weight
    codebook_dim = model.config.codebook_dim
    token_component = F.conv1d(
        token_vectors.transpose(1, 2), weight[:, :codebook_dim], bias=None
    ).transpose(1, 2)
    spectral_component = F.conv1d(
        masked_spectrogram.transpose(1, 2), weight[:, codebook_dim:], bias=None
    ).transpose(1, 2)
    combined = token_component + spectral_component
    bias = model.decoder.input_projection.bias
    if bias is not None:
        combined = combined + bias
    return token_component, spectral_component, combined


def _new_split_statistics():
    names = (
        "log_spectrogram",
        "masked_log_spectrogram",
        "encoder_features",
        "token_vectors",
        "log_spectrogram_frame_l2",
        "masked_log_spectrogram_frame_l2",
        "encoder_features_frame_l2",
        "token_vectors_frame_l2",
        "token_projection",
        "spectral_projection",
        "combined_projection",
        "token_projection_frame_l2",
        "spectral_projection_frame_l2",
        "combined_projection_frame_l2",
    )
    return {name: TensorStatistics() for name in names}


def _measure_split(model, sources, device, mask_ratio):
    statistics = _new_split_statistics()
    quantization_square_error = TensorStatistics()
    total_frames = 0
    masked_frames = 0

    with torch.inference_mode():
        for source in sources:
            waveform = read_pcm16_mono(source, model.config.sample_rate).to(device)
            log_spectrogram, _ = model.stft(waveform.unsqueeze(0))
            mask = random_frame_mask(
                1, log_spectrogram.shape[1], mask_ratio, torch.device(device)
            )
            masked_spectrogram = log_spectrogram.masked_fill(
                mask.unsqueeze(-1), 0.0
            )
            encoder_features = model.encoder(log_spectrogram)
            encoded = model.quantizer(encoder_features)
            token_vectors = encoded["quantized"]
            token_projection, spectral_projection, combined_projection = (
                _projection_contributions(
                    model, token_vectors, masked_spectrogram
                )
            )

            tensors = {
                "log_spectrogram": log_spectrogram,
                "masked_log_spectrogram": masked_spectrogram,
                "encoder_features": encoder_features,
                "token_vectors": token_vectors,
                "token_projection": token_projection,
                "spectral_projection": spectral_projection,
                "combined_projection": combined_projection,
            }
            for name, tensor in tensors.items():
                statistics[name].update(tensor)
            for name, tensor in (
                ("log_spectrogram", log_spectrogram),
                ("masked_log_spectrogram", masked_spectrogram),
                ("encoder_features", encoder_features),
                ("token_vectors", token_vectors),
                ("token_projection", token_projection),
                ("spectral_projection", spectral_projection),
                ("combined_projection", combined_projection),
            ):
                statistics[f"{name}_frame_l2"].update(tensor.square().sum(-1).sqrt())
            quantization_square_error.update(
                (encoder_features - token_vectors).square()
            )
            total_frames += mask.numel()
            masked_frames += int(mask.sum())

    result = {
        name: accumulator.summary() for name, accumulator in statistics.items()
    }
    result["quantization_rmse"] = math.sqrt(
        quantization_square_error.sum / quantization_square_error.count
    )
    result["frame_count"] = total_frames
    result["masked_frame_count"] = masked_frames
    result["actual_mask_ratio"] = masked_frames / total_frames
    result["scale_ratios"] = {
        "token_to_original_spectrum_rms": _ratio(
            result["token_vectors"]["rms"], result["log_spectrogram"]["rms"]
        ),
        "token_to_masked_spectrum_rms": _ratio(
            result["token_vectors"]["rms"], result["masked_log_spectrogram"]["rms"]
        ),
        "token_to_original_spectrum_absolute_mean": _ratio(
            result["token_vectors"]["absolute_mean"],
            result["log_spectrogram"]["absolute_mean"],
        ),
        "token_to_spectral_projection_rms": _ratio(
            result["token_projection"]["rms"],
            result["spectral_projection"]["rms"],
        ),
        "token_to_spectral_projection_absolute_mean": _ratio(
            result["token_projection"]["absolute_mean"],
            result["spectral_projection"]["absolute_mean"],
        ),
        "token_to_spectral_projection_frame_l2_rms": _ratio(
            result["token_projection_frame_l2"]["rms"],
            result["spectral_projection_frame_l2"]["rms"],
        ),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mask-ratio", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0.0 < args.mask_ratio < 1.0:
        raise ValueError("mask-ratio must be in (0, 1)")

    seed_everything(args.seed)
    root = Path.cwd()
    checkpoint = Path(args.checkpoint)
    manifest = Path(args.manifest)
    model, metadata = load_checkpoint(checkpoint, args.device)
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    result = {
        "evaluation_scope": "real_audio_input_scale_diagnostic_not_performance",
        "label": args.label,
        "checkpoint": _relative(checkpoint, root),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_step": metadata.get("step"),
        "seed": args.seed,
        "requested_mask_ratio": args.mask_ratio,
        "device": args.device,
        "sample_counts": {},
        "splits": {},
        "model_config": model.config.to_dict(),
        "method": {
            "spectrogram": "log1p(linear STFT magnitude)",
            "token_vectors": "evaluation-mode straight-through VQ output",
            "projection_components": (
                "Exact Decoder input Conv1d token and spectral contributions; "
                "bias excluded from separate components and included in combined"
            ),
        },
        "interpretation_boundary": (
            "Scale imbalance alone does not establish causation or watermark "
            "performance. No parameter is updated and no checkpoint is saved."
        ),
    }
    for split in ("train", "val"):
        sources = []
        for row in rows:
            if row["split"] != split:
                continue
            path = Path(row["path"])
            sources.append(path if path.is_absolute() else manifest.parent / path)
        if not sources:
            raise RuntimeError(f"No {split} utterances found")
        print(f"Measuring {args.label} / {split}: {len(sources)} clips", flush=True)
        result["sample_counts"][split] = len(sources)
        result["splits"][split] = _measure_split(
            model, sources, args.device, args.mask_ratio
        )
        split_result = result["splits"][split]
        print(
            json.dumps(
                {
                    "split": split,
                    "frames": split_result["frame_count"],
                    "log_spectrogram_rms": split_result["log_spectrogram"]["rms"],
                    "token_vector_rms": split_result["token_vectors"]["rms"],
                    "quantization_rmse": split_result["quantization_rmse"],
                    **split_result["scale_ratios"],
                },
                indent=2,
            ),
            flush=True,
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
