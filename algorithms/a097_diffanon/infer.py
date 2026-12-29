"""Inference entry point for anonymized codec embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from diffanon.data import FeatureBundle, load_npz
from diffanon.diffusion import DiffusionSchedule, ddim_sample
from diffanon.model import DiffAnon, DiffAnonConfig


def _guidance_value(value: str) -> float | None:
    if value.lower() in {"none", "null", "off"}:
        return None
    return float(value)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True, help=".npz with semantic/prosody/speaker")
    p.add_argument("--output", type=Path, required=True, help=".npy anonymized full codec embedding")
    p.add_argument("--prosody-guidance", type=_guidance_value, default=1.0)
    p.add_argument("--within-guidance", type=float, default=None,
                   help="word-internal prosody guidance; independent of rhythm guidance")
    p.add_argument("--rhythm-guidance", type=float, default=None,
                   help="cross-word rhythm guidance; set 0 to suppress source rhythm")
    p.add_argument("--speaker-guidance", type=_guidance_value, default=None)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device)
    cfg = DiffAnonConfig(**ckpt.get("config", {}))
    model = DiffAnon(cfg).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    item = load_npz(args.input, cfg.embedding_dim, cfg.prosody_dim, cfg.speaker_dim)
    if str(ckpt.get("leakage_id", "")) != item.leakage_id:
        raise ValueError("feature cache leakage-gate identity does not match diffusion checkpoint")
    device = torch.device(args.device)
    semantic = torch.from_numpy(item.semantic)[None].to(device)
    prosody = torch.from_numpy(item.prosody)[None].to(device)
    speaker = torch.from_numpy(item.speaker)[None].to(device)
    hierarchy = cfg.phone_vocab_size > 0 or cfg.rhythm_dim > 0
    if hierarchy and (item.rhythm is None or item.phone_ids is None
                      or item.word_position is None or item.word_boundary is None):
        raise ValueError("checkpoint requires phone/word/rhythm arrays in the input feature cache")
    if cfg.phone_vocab_size > 0 and item.phone_vocab_id != cfg.phone_vocab_id:
        raise ValueError("input feature cache phone vocabulary does not match the checkpoint")
    if cfg.ssl_dim > 0 and (item.ssl is None or item.ssl.shape[-1] != cfg.ssl_dim):
        raise ValueError(f"checkpoint requires cached SSL features with dimension {cfg.ssl_dim}")
    if cfg.ssl_dim > 0 and item.ssl_model_id != cfg.ssl_model_id:
        raise ValueError("cached SSL model identity does not match the diffusion checkpoint")
    if cfg.ssl_dim == 0 and item.ssl is not None:
        raise ValueError("input cache contains SSL features but checkpoint was not trained with them")
    if cfg.dialogue_context_dim > 0 and (
            item.dialogue_context is None
            or item.dialogue_context.shape[-1] != cfg.dialogue_context_dim):
        raise ValueError(
            f"checkpoint requires dialogue context dimension {cfg.dialogue_context_dim}"
        )
    if cfg.dialogue_context_dim > 0 and item.dialogue_context_id != cfg.dialogue_context_id:
        raise ValueError("cached dialogue-context identity does not match the checkpoint")
    if cfg.dialogue_context_dim == 0 and item.dialogue_context is not None:
        raise ValueError("input cache contains dialogue context but checkpoint was not trained with it")
    conditions = {}
    if item.rhythm is not None:
        conditions["rhythm"] = torch.from_numpy(item.rhythm)[None].to(device)
    if item.phone_ids is not None:
        conditions["phone_ids"] = torch.from_numpy(item.phone_ids)[None].to(device).long()
    if item.word_position is not None:
        conditions["word_position"] = torch.from_numpy(item.word_position)[None].to(device)
    if item.word_boundary is not None:
        conditions["word_boundary"] = torch.from_numpy(item.word_boundary)[None].to(device)
    if item.ssl is not None:
        conditions["ssl"] = torch.from_numpy(item.ssl)[None].to(device)
    if item.dialogue_context is not None:
        conditions["dialogue_context"] = torch.from_numpy(item.dialogue_context)[None].to(device)
    schedule = DiffusionSchedule(cfg.diffusion_steps, cfg.beta_start, cfg.beta_end).to(device)
    within_guidance = rhythm_guidance = None
    prosody_guidance = args.prosody_guidance
    if hierarchy:
        within_guidance = 1.0 if args.within_guidance is None else args.within_guidance
        rhythm_guidance = 0.0 if args.rhythm_guidance is None else args.rhythm_guidance
        prosody_guidance = None
    out = ddim_sample(
        model, schedule, semantic, prosody, speaker, steps=args.steps,
        prosody_guidance=prosody_guidance, speaker_guidance=args.speaker_guidance,
        within_guidance=within_guidance, rhythm_guidance=rhythm_guidance,
        **conditions,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, out[0].float().cpu().numpy())
    print(f"saved {args.output} shape={tuple(out.shape)}")


if __name__ == "__main__":
    main()
