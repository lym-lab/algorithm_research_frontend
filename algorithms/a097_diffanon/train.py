"""Train DiffAnon on cached SpeechTokenizer/MPM/FreeVC features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from diffanon.data import NPZFeatureDataset, collate_crop
from diffanon.diffusion import DiffusionSchedule, diffusion_loss
from diffanon.model import DiffAnon, DiffAnonConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, help="directory of cached .npz features")
    p.add_argument("--out", type=Path, default=Path("checkpoints/diffanon.pt"))
    p.add_argument("--steps", type=int, default=400_000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--frames", type=int, default=256, help="crop/pad length for batching")
    p.add_argument("--embedding-dim", type=int, default=1024)
    p.add_argument("--prosody-dim", type=int, default=256)
    p.add_argument("--speaker-dim", type=int, default=256)
    p.add_argument("--channels", type=int, default=1024,
                   help="denoiser width (reduce for CPU experiments)")
    p.add_argument("--blocks", type=int, default=40,
                   help="denoiser depth (reduce for CPU experiments)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true", help="run a tiny synthetic sanity check")
    p.add_argument("--log-every", type=int, default=100)
    return p.parse_args()


def synthetic_batch(batch: int, frames: int, device: str,
                    embedding_dim: int, prosody_dim: int,
                    speaker_dim: int) -> dict[str, torch.Tensor]:
    target = torch.randn(batch, frames, embedding_dim, device=device)
    semantic = target + 0.05 * torch.randn_like(target)
    prosody = torch.randn(batch, frames, prosody_dim, device=device)
    speaker = torch.randn(batch, speaker_dim, device=device)
    return {"target": target, "semantic": semantic, "prosody": prosody, "speaker": speaker}


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)
    device = torch.device(args.device)
    ds = None
    if not args.smoke:
        if args.features is None:
            raise SystemExit("--features is required unless --smoke is given")
        ds = NPZFeatureDataset(
            args.features, args.embedding_dim, args.prosody_dim, args.speaker_dim,
        )
    sample = ds[0] if ds is not None else {}
    if ds is not None and "ssl" in ds.optional_keys and not ds.ssl_model_id:
        raise SystemExit("SSL feature caches must record `ssl_model_id`; regenerate them with --ssl-model")
    if ds is not None and "phone_ids" in ds.optional_keys and not ds.phone_vocab_id:
        raise SystemExit("phone-level caches must record their phone_vocab_id; regenerate them with --phone-vocab")
    # Optional hierarchy dimensions are inferred from the cache. Legacy
    # caches therefore keep the original architecture and checkpoint keys.
    cfg = DiffAnonConfig(
        embedding_dim=args.embedding_dim,
        prosody_dim=args.prosody_dim,
        speaker_dim=args.speaker_dim,
        rhythm_dim=(sample["rhythm"].shape[-1] if "rhythm" in sample else 0),
        phone_vocab_size=(max(2, ds.max_phone_id + 1)
                          if ds is not None and "phone_ids" in sample else 0),
        ssl_dim=(sample["ssl"].shape[-1] if "ssl" in sample else 0),
        ssl_model_id=(ds.ssl_model_id if ds is not None and "ssl" in sample else ""),
        phone_vocab_id=(ds.phone_vocab_id if ds is not None and "phone_ids" in sample else ""),
        dialogue_context_dim=(sample["dialogue_context"].shape[-1]
                              if "dialogue_context" in sample else 0),
        dialogue_context_id=(ds.dialogue_context_id
                             if ds is not None and "dialogue_context" in sample else ""),
        channels=64 if args.smoke else args.channels,
        blocks=2 if args.smoke else args.blocks,
    )
    model = DiffAnon(cfg).to(device)
    schedule = DiffusionSchedule(cfg.diffusion_steps, cfg.beta_start, cfg.beta_end).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        total = 3
        loader = None
    else:
        assert ds is not None
        loader = iter(DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                 collate_fn=lambda b: collate_crop(b, args.frames)))
        total = args.steps

    model.train()
    for step in range(1, total + 1):
        if loader is None:
            batch = synthetic_batch(
                args.batch_size, args.frames, str(device), cfg.embedding_dim,
                cfg.prosody_dim, cfg.speaker_dim,
            )
        else:
            try:
                batch = next(loader)
            except StopIteration:
                loader = iter(DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                         collate_fn=lambda b: collate_crop(b, args.frames)))
                batch = next(loader)
        batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
        loss = diffusion_loss(
            model, schedule, batch["target"], batch["semantic"], batch["prosody"],
            batch["speaker"], batch.get("frame_mask"),
            rhythm=batch.get("rhythm"), phone_ids=batch.get("phone_ids"),
            word_position=batch.get("word_position"),
            word_boundary=batch.get("word_boundary"), ssl=batch.get("ssl"),
            dialogue_context=batch.get("dialogue_context"),
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % args.log_every == 0 or step == total:
            print(json.dumps({"step": step, "loss": float(loss.detach().cpu())}), flush=True)

    torch.save({"config": vars(cfg), "model": model.state_dict(), "step": total,
                "leakage_id": (ds.leakage_id if ds is not None else "")}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
