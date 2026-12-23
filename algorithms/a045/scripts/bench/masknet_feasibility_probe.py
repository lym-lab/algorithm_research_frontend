"""One-step MaskNet router feasibility probe. No optimizer, no parameter update.

Measures forward and forward+gradient cost through frozen AudioSeal and PerTh
detectors on CPU. This is a feasibility measurement, not a training run.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchaudio

REPO = Path(__file__).resolve().parents[2]
_WORKTREE = REPO / "history-cebe3e6"
if not _WORKTREE.is_dir():
    _WORKTREE = REPO.parent / "history-cebe3e6"
for _p in (str(REPO / "scripts"), str(_WORKTREE / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audioseal_st.models import MaskNet  # noqa: E402
from bench.common import MESSAGE, load_models, load_wave, message_tensor, sha256_file  # noqa: E402


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def build_router(init: str, seed: int) -> MaskNet:
    torch.manual_seed(seed)
    router = MaskNet(channels=32, layers=3, kernel_size=15, activation="sigmoid")
    if init == "historical":
        router.load_state_dict(
            torch.load(REPO / "weights/masknet.pt", map_location="cpu", weights_only=True)
        )
    return router


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default="data/bench/test/5694-64029-0028.wav")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--init", choices=["random", "historical"], default="random")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--snr-db", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    models = load_models(load_mask=False, threads=args.threads)
    x = load_wave(REPO / args.audio)[..., : int(round(args.seconds * 16000))].contiguous()
    msg = message_tensor(MESSAGE)
    router = build_router(args.init, args.seed).eval()
    for module in (models.base_gen, models.base_det, models.perth.perth_net):
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    for parameter in router.parameters():
        parameter.requires_grad_(True)

    t0 = time.perf_counter()
    with torch.no_grad():
        da = models.base_gen.get_watermark(x, 16000, message=msg)
        da = (x + da).clamp(-1, 1) - x
        px = np.asarray(
            models.perth.apply_watermark(x.flatten().numpy(), sample_rate=16000),
            dtype=np.float32,
        ).reshape(-1)
        px = np.pad(px[: x.shape[-1]], (0, max(0, x.shape[-1] - len(px))))
        dp = torch.from_numpy(px).view(1, 1, -1) - x
    residual_seconds = time.perf_counter() - t0

    def loss_and_scores() -> tuple[torch.Tensor, dict, dict]:
        masks = router(x)
        y = x + masks[:, :1] * da + masks[:, 1:2] * dp
        noise = torch.randn_like(y)
        scale = (y.square().mean() / (noise.square().mean() * 10 ** (args.snr_db / 10))).sqrt()
        y_att = y + noise * scale

        presence, _ = models.base_det(y_att, sample_rate=16000)
        p_a = presence[:, 1, :].clamp(1e-6, 1 - 1e-6)
        loss_a = torch.nn.functional.binary_cross_entropy(p_a, torch.ones_like(p_a))

        y32 = torchaudio.functional.resample(y_att.reshape(-1), 16000, 32000)
        magnitude, _ = models.perth.perth_net.ap.signal_to_magphase(y32)
        c_p_raw = models.perth.perth_net.decoder(magnitude[None])[0]
        loss_p = 1 - c_p_raw.clamp(0, 1)

        loss_w = torch.nn.functional.mse_loss(y, x)
        envelope = torch.nn.functional.avg_pool1d(y.abs(), 513, stride=1, padding=256)
        quiet = ((0.01 - envelope) / 0.01).clamp_min(0)
        loss_q = (masks.sum(1) * quiet).mean()
        loss_r = 0.001 * masks[:, 0].mean() + 0.1 * masks[:, 1].mean()
        total = loss_a + loss_p + loss_w + loss_q + loss_r
        details = {
            "loss_total": float(total.detach()),
            "loss_A": float(loss_a.detach()),
            "loss_P": float(loss_p.detach()),
            "loss_wav": float(loss_w.detach()),
            "loss_quiet": float(loss_q.detach()),
            "loss_reg": float(loss_r.detach()),
            "p_A_mean": float(p_a.mean().detach()),
            "c_P_raw": float(c_p_raw.detach()),
            "c_P_clamped": float(c_p_raw.clamp(0, 1).detach()),
            "mask_A_mean": float(masks[:, 0].mean().detach()),
            "mask_P_mean": float(masks[:, 1].mean().detach()),
            "mask_A_min": float(masks[:, 0].min().detach()),
            "mask_A_max": float(masks[:, 0].max().detach()),
            "mask_P_min": float(masks[:, 1].min().detach()),
            "mask_P_max": float(masks[:, 1].max().detach()),
            "snr_db_vs_clean": float(
                10 * torch.log10(
                    x.square().mean() / (y - x).square().mean().clamp_min(1e-12)
                ).detach()
            ),
        }
        return total, details, {"y": y, "masks": masks}

    t0 = time.perf_counter()
    with torch.no_grad():
        total_f, details_f, aux_f = loss_and_scores()
    forward_seconds = time.perf_counter() - t0
    peak_after_forward = rss_mb()

    t0 = time.perf_counter()
    total, details, _ = loss_and_scores()
    params = tuple(router.parameters())
    grads = torch.autograd.grad(total, params, allow_unused=True)
    backward_seconds = time.perf_counter() - t0
    peak_after_backward = rss_mb()

    grad_norms = []
    for parameter, grad in zip(params, grads):
        grad_norms.append(None if grad is None else float(torch.sqrt(grad.square().sum())))
    final_grad = grads[-2]  # final Conv1d weight, shape (2, channels, kernel)
    channel_grads = {
        "mask_A": None if final_grad is None else float(torch.sqrt(final_grad[0].square().sum())),
        "mask_P": None if final_grad is None else float(torch.sqrt(final_grad[1].square().sum())),
    }

    out = {
        "schema": "a045.masknet.feasibility_probe.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "CPU forward/backward feasibility only; no optimizer, no parameter update",
        "init": args.init,
        "seed": args.seed,
        "audio": args.audio,
        "audio_sha256": sha256_file(REPO / args.audio),
        "seconds": args.seconds,
        "samples": int(x.shape[-1]),
        "sample_rate": 16000,
        "snr_db_for_training_noise": args.snr_db,
        "router": {
            "channels": 32, "layers": 3, "kernel_size": 15, "activation": "sigmoid",
            "parameters": sum(p.numel() for p in router.parameters()),
        },
        "weights": {
            "weights/masknet.pt": sha256_file(REPO / "weights/masknet.pt"),
            "weights/converted/generator_base.restricted.pt": sha256_file(
                REPO / "weights/converted/generator_base.restricted.pt"
            ),
            "weights/converted/detector_base.restricted.pt": sha256_file(
                REPO / "weights/converted/detector_base.restricted.pt"
            ),
        },
        "environment": {
            "torch": torch.__version__,
            "torchaudio": torchaudio.__version__,
            "cuda": torch.version.cuda,
            "cpu_count": torch.get_num_threads(),
            "threads": args.threads,
        },
        "timing_seconds": {
            "residual_precompute": round(residual_seconds, 4),
            "forward_no_grad": round(forward_seconds, 4),
            "forward_plus_grad": round(backward_seconds, 4),
        },
        "peak_rss_mb": {
            "after_forward": round(peak_after_forward, 1),
            "after_backward": round(peak_after_backward, 1),
        },
        "forward": details_f,
        "forward_plus_grad": details,
        "grad_norms": grad_norms,
        "final_layer_channel_grad_norms": channel_grads,
        "updates_parameters": False,
        "optimizer": None,
        "notes": [
            "Loss weights are provisional (all 1 except the paper-reported reg coefficients); the paper does not disclose lambda_A/lambda_P/lambda_w/lambda_q.",
            "The forward+grad pass uses torch.autograd.grad and never calls optimizer.step().",
            "P confidence is taken from the internal PerTh decoder at 32 kHz; the public get_watermark() detaches and rounds and cannot train the router.",
        ],
    }
    outdir = REPO / args.out
    outdir.parent.mkdir(parents=True, exist_ok=True)
    outdir.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("init", "seconds", "timing_seconds", "peak_rss_mb", "final_layer_channel_grad_norms")}, indent=2))


if __name__ == "__main__":
    main()