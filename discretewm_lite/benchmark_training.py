"""Benchmark the production Stage-1 training step on fixed random waveforms."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from .config import ModelConfig
from .losses import MultiResolutionSTFTLoss
from .models.model import DiscreteWMLite
from .train_stage1 import stage1_batch
from .training import resolve_device, seed_everything


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def measured_step(model, optimizer, waveform, stft_loss, weights, device):
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    loss, metrics = stage1_batch(
        model,
        {"waveform": waveform},
        stft_loss,
        weights,
        attack=True,
    )
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite benchmark loss: {float(loss)}")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    synchronize(device)
    elapsed = time.perf_counter() - started
    result = {
        "seconds": elapsed,
        "loss": float(loss.detach()),
        "codebook_perplexity": float(metrics["codebook_perplexity"]),
    }
    if device.type == "cuda":
        result["peak_memory_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--segment-samples", type=int, default=24_000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", default="results/model/data60/benchmark.json"
    )
    args = parser.parse_args()
    if not args.batch_sizes or any(size <= 0 for size in args.batch_sizes):
        raise ValueError("batch sizes must be positive integers")
    if args.warmup < 0 or args.repeats <= 0 or args.segment_samples <= 0:
        raise ValueError("warmup must be nonnegative; repeats and samples must be positive")

    device = resolve_device(args.device)
    model_config = ModelConfig(
        hidden_dim=128,
        codebook_dim=32,
        num_codes=128,
        num_res_blocks=3,
    )
    weights = {
        "spectral": 1.0,
        "multiresolution": 0.2,
        "vq": 1.0,
        "localization": 1.0,
        "restoration": 1.0,
        "token_cycle": 0.0,
    }
    output = Path(args.output)
    report = {
        "created_at": datetime.now().astimezone().isoformat(),
        "status": "running",
        "device": str(device),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "cuda_device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else None
        ),
        "model_config": asdict(model_config),
        "cvq_enabled": True,
        "waveform": "fixed uniform random values in [-1, 1], generated on CPU with seed 42",
        "segment_samples": args.segment_samples,
        "segment_seconds": args.segment_samples / model_config.sample_rate,
        "warmup_steps_per_batch_size": args.warmup,
        "measured_steps_per_batch_size": args.repeats,
        "results": [],
    }
    write_report(output, report)

    for batch_size in args.batch_sizes:
        seed_everything(args.seed)
        model = DiscreteWMLite(model_config).to(device)
        model.quantizer.configure_cvq(enabled=True)
        model.train()
        stft_loss = MultiResolutionSTFTLoss((256, 128, 64)).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=2e-4, betas=(0.9, 0.999), eps=1e-9
        )
        generator = torch.Generator(device="cpu").manual_seed(args.seed)
        waveform = (
            torch.rand(
                batch_size,
                args.segment_samples,
                generator=generator,
                dtype=torch.float32,
            )
            * 2.0
            - 1.0
        ).to(device)
        for _ in range(args.warmup):
            measured_step(model, optimizer, waveform, stft_loss, weights, device)
        measurements = [
            measured_step(model, optimizer, waveform, stft_loss, weights, device)
            for _ in range(args.repeats)
        ]
        seconds = [item["seconds"] for item in measurements]
        result = {
            "batch_size": batch_size,
            "steps": measurements,
            "seconds_mean": statistics.mean(seconds),
            "seconds_min": min(seconds),
            "seconds_max": max(seconds),
            "seconds_stdev": statistics.stdev(seconds) if len(seconds) > 1 else 0.0,
            "estimated_1000_steps_minutes": statistics.mean(seconds) * 1000 / 60,
            "estimated_5000_steps_hours": statistics.mean(seconds) * 5000 / 3600,
            "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        }
        if device.type == "cuda":
            peak = [item["peak_memory_mib"] for item in measurements]
            result["peak_memory_mib_mean"] = statistics.mean(peak)
            result["peak_memory_mib_max"] = max(peak)
        if not all(math.isfinite(item["loss"]) for item in measurements):
            raise RuntimeError("Benchmark produced a non-finite recorded loss")
        report["results"].append(result)
        write_report(output, report)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        del model, optimizer, stft_loss, waveform
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report["status"] = "completed"
    write_report(output, report)
    print(f"Benchmark report: {output}", flush=True)


if __name__ == "__main__":
    main()
