"""Train EoT-VoiceShield: Channel-Robust Wave-U-Net via Expectation over Transformation
with differentiable low-pass, codec-proxy spectral masking, and AWGN channel layers."""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
REPRO = ROOT / "repro"
sys.path[:0] = [str(REPRO), str(REPRO / "train_deps")]

from train_whitebox import (
    BATCH_SIZE,
    NOISE_OUTPUT,
    RATE,
    FreeVCConditioning,
    Split,
    apply_noise,
    build_model,
    prepare_reference_cache,
    save_checkpoint,
)


def diff_lowpass(x: torch.Tensor, cutoff_hz: float) -> torch.Tensor:
    """Differentiable smooth FFT low-pass filter on (B, T) waveforms."""
    n = x.shape[-1]
    spec = torch.fft.rfft(x, dim=-1)
    freqs = torch.fft.rfftfreq(n, d=1.0 / RATE, device=x.device)
    # Smooth 4th-order Butterworth-like magnitude response
    ratio = freqs / max(cutoff_hz, 500.0)
    mask = 1.0 / torch.sqrt(1.0 + ratio.pow(8))
    return torch.fft.irfft(spec * mask.unsqueeze(0), n=n, dim=-1)


def diff_codec_proxy(x: torch.Tensor, cutoff_hz: float, floor_ratio: float) -> torch.Tensor:
    """Differentiable psychoacoustic codec proxy: band-limit + soft spectral floor + quantization noise."""
    n = x.shape[-1]
    spec = torch.fft.rfft(x, dim=-1)
    freqs = torch.fft.rfftfreq(n, d=1.0 / RATE, device=x.device)
    lp = 1.0 / torch.sqrt(1.0 + (freqs / cutoff_hz).pow(8))
    mag = spec.abs()
    thresh = mag.amax(dim=-1, keepdim=True) * floor_ratio
    # Soft shrinkage suppresses tiny high-frequency/masked bins like MP3/Opus
    shrink = F.relu(mag - thresh) / (mag + 1e-8)
    # Straight-through style spectral magnitude jitter
    jitter = 1.0 + 0.05 * torch.randn_like(mag)
    spec_out = spec * lp.unsqueeze(0) * shrink * jitter
    return torch.fft.irfft(spec_out, n=n, dim=-1)


def diff_awgn(x: torch.Tensor, snr_db: float) -> torch.Tensor:
    sig_pow = x.square().mean(dim=-1, keepdim=True)
    noise = torch.randn_like(x)
    noise_pow = noise.square().mean(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = (sig_pow / noise_pow).sqrt() * (10.0 ** (-snr_db / 20.0))
    return x + scale * noise


def apply_stochastic_channel(x: torch.Tensor, rng: random.Random) -> torch.Tensor:
    mode = rng.choice(("lowpass", "codec", "codec_noise", "awgn", "lowpass_narrow"))
    if mode == "lowpass":
        y = diff_lowpass(x, rng.uniform(3100.0, 3800.0))
    elif mode == "lowpass_narrow":
        y = diff_lowpass(x, rng.uniform(2800.0, 3400.0))
    elif mode == "codec":
        y = diff_codec_proxy(x, rng.uniform(3400.0, 4800.0), rng.uniform(0.005, 0.02))
    elif mode == "codec_noise":
        y = diff_codec_proxy(x, rng.uniform(3200.0, 4200.0), rng.uniform(0.004, 0.015))
        y = diff_awgn(y, rng.uniform(18.0, 24.0))
    else:
        y = diff_awgn(x, rng.uniform(16.0, 22.0))
    return y / y.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)


def cs_loss(encoded, protected, alternate, push_weight=0.15):
    same = F.cosine_similarity(encoded, protected)
    target = F.cosine_similarity(encoded, alternate)
    loss = (1.0 - target + push_weight * same.clamp_min(0.0)).mean()
    return loss, same.mean(), target.mean()


def eot_batch_loss(model, batch, conditioning, snr_db, rng, push_weight=0.15):
    waveforms, protected, alternate = batch
    noise = model(waveforms, snr_db, protected, alternate)[NOISE_OUTPUT].squeeze(1)
    clean = waveforms[:, 0, model.shapes["output_start_frame"]:model.shapes["output_end_frame"]]
    shielded = apply_noise(clean, noise, snr_db)
    shielded = shielded / shielded.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)

    degraded = apply_stochastic_channel(shielded, rng)

    enc_clean = conditioning.encode_batch(shielded)
    enc_deg = conditioning.encode_batch(degraded)

    loss_clean, same_clean, tgt_clean = cs_loss(enc_clean, protected, alternate, push_weight)
    loss_deg, same_deg, tgt_deg = cs_loss(enc_deg, protected, alternate, push_weight)
    total_loss = 0.3 * loss_clean + 0.7 * loss_deg
    return total_loss, same_clean, tgt_clean, same_deg, tgt_deg


@torch.no_grad()
def validate_eot(model, split, snr_db, seed, batches, push_weight=0.15):
    model.eval()
    rng = random.Random(seed)
    vals = []
    for _ in range(batches):
        batch = split.batch(rng.sample(split.paths, BATCH_SIZE), rng)
        vals.append(torch.stack(eot_batch_loss(model, batch, split.conditioning, snr_db, rng, push_weight)))
    model.train()
    return torch.stack(vals).mean(dim=0).tolist()


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()
    model = build_model().to(args.device)
    init_ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(init_ckpt["model"], strict=True)
    print(f"Warm-started EoT-VoiceShield from {args.init_checkpoint} (step {init_ckpt.get('step')})", flush=True)

    conditioning = FreeVCConditioning(args.speaker_weights, args.device, wav_cache_size=args.wav_cache_size)
    wav_root = args.wav_root.resolve()
    train = Split("train", args.split_dir, wav_root, conditioning, model.shapes, False)
    val = Split("val", args.split_dir, wav_root, conditioning, model.shapes, False)

    with args.speaker_weights.open("rb") as f:
        weights_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    cache_cfg = {
        "device": args.device,
        "torch": str(torch.__version__),
        "wav_root": str(wav_root),
        "speaker_weights_sha256": weights_sha256,
    }
    available_paths = {"train": train.available_paths_sha256, "val": val.available_paths_sha256}
    if args.reference_cache:
        prepare_reference_cache(conditioning, train.paths + val.paths, args.reference_cache, cache_cfg, available_paths)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.max_lr, foreach=False)
    rng = random.Random(args.seed)
    epoch_batches = len(train.paths) // BATCH_SIZE
    cycle_batches = max(1, epoch_batches // 2)

    val_log = args.run_dir / "validation.jsonl"
    best_loss = math.inf
    best_entry = None

    def record(step):
        nonlocal best_loss, best_entry
        loss, sc, tc, sd, td = validate_eot(model, val, args.snr_db, args.seed + 1, args.validation_batches, args.push_weight)
        entry = {
            "step": step,
            "loss": loss,
            "clean_protected_cosine": sc,
            "clean_alternate_cosine": tc,
            "channel_protected_cosine": sd,
            "channel_alternate_cosine": td,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
        with val_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        print(entry, flush=True)
        if loss < best_loss:
            best_loss = loss
            best_entry = entry
            save_checkpoint(
                args.run_dir / "best.pt",
                {
                    "model": model.state_dict(),
                    "step": step,
                    "snr_db": args.snr_db,
                    "objective": "eot_cs",
                    "init_checkpoint": str(args.init_checkpoint.resolve()),
                },
            )
        return entry

    initial = record(0)
    order = []
    for step in range(1, args.steps + 1):
        epoch_step = (step - 1) % epoch_batches
        if epoch_step == 0:
            order = train.paths.copy()
            rng.shuffle(order)
        cycle_step = epoch_step % cycle_batches
        lr = args.min_lr + (args.max_lr - args.min_lr) * (1.0 + math.cos(math.pi * cycle_step / cycle_batches)) / 2.0
        optimizer.param_groups[0]["lr"] = lr
        paths = order[epoch_step * BATCH_SIZE:(epoch_step + 1) * BATCH_SIZE]
        optimizer.zero_grad(set_to_none=True)
        loss, _, _, _, _ = eot_batch_loss(model, train.batch(paths, rng), conditioning, args.snr_db, rng, args.push_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite EoT loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        if step % args.validate_every == 0 or step == args.steps:
            final = record(step)

    summary = {
        "method": "EoT-VoiceShield (differentiable band-limited + codec-proxy + AWGN channel-robust fine-tuning)",
        "init_checkpoint": str(args.init_checkpoint.resolve()),
        "steps": args.steps,
        "snr_db": args.snr_db,
        "push_weight": args.push_weight,
        "max_lr": args.max_lr,
        "min_lr": args.min_lr,
        "initial_validation": initial,
        "best_validation": best_entry,
        "final_validation": final,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    if args.device == "cuda":
        summary["gpu"] = torch.cuda.get_device_name(0)
        summary["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        summary["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-checkpoint", type=Path, required=True)
    parser.add_argument("--speaker-weights", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reference-cache", type=Path, default=None)
    parser.add_argument("--wav-root", type=Path, default=REPRO / "data" / "wav16_soxr_trim20")
    parser.add_argument("--split-dir", type=Path, default=REPRO / "data" / "full_soxr_trim20")
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--validate-every", type=int, default=3000)
    parser.add_argument("--validation-batches", type=int, default=150)
    parser.add_argument("--snr-db", type=float, default=20.0)
    parser.add_argument("--push-weight", type=float, default=0.15)
    parser.add_argument("--max-lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--wav-cache-size", type=int, default=20000)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
