"""End-to-end DiffAnon inference: source WAV -> anonymized WAV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from diffanon.audio import load_wav, save_wav
from diffanon.alignment import (canonicalize_word_timing, frame_alignment_features,
                                get_alignment, read_jsonl_alignments,
                                phone_vocab_identity, warp_frames_to_canonical)
from diffanon.codec import CodecConfig, SpeechCodec
from diffanon.model import DiffAnon, DiffAnonConfig
from diffanon.mpm import MPMConfig, MaskedProsodyModel
from diffanon.speaker import SpeakerEncoder, SpeakerEncoderConfig
from diffanon.system import DiffAnonSystem, align_frames
from diffanon.ssl import extract_ssl_frames, load_ssl_encoder
from diffanon.leakage import (attribute_speaker, build_leakage_gates,
                              extract_prosody_patterns, leakage_configuration_identity,
                              load_leakage_probe, word_rhythm_features)


def guidance(value: str) -> float | None:
    return None if value.lower() in {"none", "null", "off"} else float(value)


def load_model(path: Path, cls, config_cls, device: str, return_checkpoint: bool = False):
    checkpoint = torch.load(path, map_location=device)
    model = cls(config_cls(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return (model, checkpoint) if return_checkpoint else model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--pseudo-reference", type=Path)
    target.add_argument("--pseudo-pool", type=Path,
                        help="NPZ produced by build_pseudo_speakers.py")
    p.add_argument("--codec", type=Path, required=True)
    p.add_argument("--mpm", type=Path, required=True)
    p.add_argument("--speaker", type=Path, required=True)
    p.add_argument("--diffusion", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prosody-guidance", type=guidance, default=1.0)
    p.add_argument("--within-guidance", type=float, default=None,
                   help="hierarchical guidance for word-internal prosody (default: 1)")
    p.add_argument("--rhythm-guidance", type=float, default=None,
                   help="hierarchical guidance for cross-word rhythm (default: 0)")
    p.add_argument("--alignment", type=Path,
                   help="one-record phone/word alignment JSONL for the source WAV")
    p.add_argument("--phone-vocab", type=Path, help="phone label to ID JSON used at training")
    p.add_argument("--ssl-model", type=Path, help="optional local wav2vec2/HuBERT model directory")
    p.add_argument("--speaker-guidance", type=guidance, default=None)
    p.add_argument("--leakage-probe", type=Path,
                   help="optional trained prosody-only speaker probe for attribution gating")
    p.add_argument("--leakage-method", choices=("integrated_gradients", "grad_x_input"),
                   default="integrated_gradients")
    p.add_argument("--leakage-steps", type=int, default=32)
    p.add_argument("--leakage-threshold", type=float, default=0.5)
    p.add_argument("--leakage-strength", type=float, default=1.0)
    p.add_argument("--preserve-pattern", action="append", default=[])
    p.add_argument("--leakage-report", type=Path,
                   help="optional JSON attribution report for this utterance")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    codec = load_model(args.codec, SpeechCodec, CodecConfig, args.device)
    mpm = load_model(args.mpm, MaskedProsodyModel, MPMConfig, args.device)
    speaker = load_model(args.speaker, SpeakerEncoder, SpeakerEncoderConfig, args.device)
    diffusion, diffusion_checkpoint = load_model(
        args.diffusion, DiffAnon, DiffAnonConfig, args.device, return_checkpoint=True,
    )
    expected_leakage_id = str(diffusion_checkpoint.get("leakage_id", ""))
    system = DiffAnonSystem(codec, mpm, speaker, diffusion).to(args.device).eval()
    source = load_wav(args.source, codec.cfg.sample_rate).to(args.device)
    reference = None
    pooled = None
    if args.pseudo_reference:
        reference = load_wav(args.pseudo_reference, codec.cfg.sample_rate).to(args.device)
    else:
        with np.load(args.pseudo_pool, allow_pickle=False) as z:
            if "speakers" not in z:
                raise KeyError(f"{args.pseudo_pool} is missing the `speakers` array")
            pool = z["speakers"]
        if pool.ndim != 2 or pool.shape[0] == 0 or pool.shape[1] != diffusion.cfg.speaker_dim:
            raise ValueError(
                f"pseudo-speaker pool must be [N,{diffusion.cfg.speaker_dim}], got {pool.shape}"
            )
        pooled = torch.from_numpy(pool[args.seed % len(pool)]).float().to(args.device)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    hierarchy = (diffusion.cfg.phone_vocab_size > 0 or diffusion.cfg.rhythm_dim > 0)
    if hierarchy and args.alignment is None:
        raise SystemExit("this checkpoint requires --alignment for phone/word-level control")
    if (diffusion.cfg.ssl_dim > 0) != (args.ssl_model is not None):
        raise SystemExit("--ssl-model is required exactly when the diffusion checkpoint uses SSL features")
    conditions = {}
    source_alignment = canonical_record = None
    duration = source.numel() / codec.cfg.sample_rate
    if args.alignment is not None:
        records = read_jsonl_alignments(args.alignment)
        source_alignment = get_alignment(records, args.source, args.alignment)
    if hierarchy:
        if args.phone_vocab is None:
            raise SystemExit("--phone-vocab is required with --alignment")
        vocab = json.loads(args.phone_vocab.read_text(encoding="utf-8"))
        vocab = {str(key): int(value) for key, value in vocab.items()}
        if phone_vocab_identity(vocab) != diffusion.cfg.phone_vocab_id:
            raise ValueError("phone vocabulary does not match the one used to train this checkpoint")
        assert source_alignment is not None
        frames = codec.encode(source[None])["semantic"].shape[1]
        canonical_record = canonicalize_word_timing(source_alignment, duration)
        aligned = frame_alignment_features(
            canonical_record, frames, duration, vocab,
        )
        if max(vocab.values(), default=0) >= diffusion.cfg.phone_vocab_size:
            raise ValueError("phone vocabulary exceeds the diffusion checkpoint's embedding table")
        conditions = {
            key: torch.from_numpy(value).to(args.device)[None]
            for key, value in aligned.items() if key != "word_ids"
        }
        conditions["phone_ids"] = conditions["phone_ids"].long()
        conditions["word_ids"] = torch.from_numpy(aligned["word_ids"]).to(args.device)[None]
        conditions["alignment"] = source_alignment
    if args.ssl_model is not None:
        extractor, ssl_model, ssl_dim, model_id = load_ssl_encoder(str(args.ssl_model), args.device)
        if ssl_dim != diffusion.cfg.ssl_dim:
            raise ValueError(f"SSL model dimension {ssl_dim} != checkpoint dimension {diffusion.cfg.ssl_dim}")
        if model_id != diffusion.cfg.ssl_model_id:
            raise ValueError("local SSL model path does not match the model used when training this checkpoint")
        frames = codec.encode(source[None])["semantic"].shape[1]
        conditions["ssl"] = extract_ssl_frames(
            source, codec.cfg.sample_rate, frames, extractor, ssl_model, args.device,
        )[None]
        if hierarchy:
            conditions["ssl"] = warp_frames_to_canonical(
                conditions["ssl"][0], source_alignment, canonical_record, duration,
            )[None]
    prosody_gate = rhythm_gate = None
    if expected_leakage_id and args.leakage_probe is None:
        raise SystemExit("this diffusion checkpoint was trained with leakage gating; pass --leakage-probe and matching gate options")
    if args.leakage_probe is not None:
        leakage_probe, leakage_metadata = load_leakage_probe(args.leakage_probe, args.device)
        extraction = leakage_metadata.get("extraction", {})
        if int(extraction.get("sample_rate", codec.cfg.sample_rate)) != codec.cfg.sample_rate:
            raise ValueError("leakage probe sample rate must match codec sample rate")
        if extraction.get("uses_word_alignment") and source_alignment is None:
            raise SystemExit("this leakage probe was trained with word rhythm; provide --alignment")
        leakage_id = leakage_configuration_identity(
            args.leakage_probe, method=args.leakage_method, steps=args.leakage_steps,
            threshold=args.leakage_threshold, strength=args.leakage_strength,
            preserve_patterns=args.preserve_pattern,
        )
        if expected_leakage_id and leakage_id != expected_leakage_id:
            raise ValueError("leakage probe/gate configuration does not match the diffusion checkpoint")
        patterns = extract_prosody_patterns(
            source, codec.cfg.sample_rate,
            int(extraction.get("hop_length", 320)),
            int(extraction.get("frame_length", 640)),
        )
        if source_alignment is not None and extraction.get("uses_word_alignment"):
            raw_rhythm = word_rhythm_features(
                source_alignment, patterns.shape[1], duration,
            )
            patterns[..., -2:] = torch.from_numpy(raw_rhythm).to(patterns)
        attribution, selected, logits = attribute_speaker(
            leakage_probe, patterns, method=args.leakage_method, steps=args.leakage_steps,
        )
        prosody_gate, rhythm_gate, risk = build_leakage_gates(
            attribution, args.leakage_threshold, args.leakage_strength,
            args.preserve_pattern,
        )
        if hierarchy:
            frame_count = conditions["phone_ids"].shape[1]
        else:
            frame_count = codec.encode(source[None])["semantic"].shape[1]
        prosody_gate = align_frames(prosody_gate[..., None], frame_count)[..., 0]
        rhythm_gate = align_frames(rhythm_gate, frame_count)
        if hierarchy and canonical_record is not None and source_alignment is not None:
            prosody_gate = warp_frames_to_canonical(
                prosody_gate[0, :, None], source_alignment, canonical_record, duration,
            )[None, :, 0]
            rhythm_gate = warp_frames_to_canonical(
                rhythm_gate[0], source_alignment, canonical_record, duration,
            )[None]
        if args.leakage_report:
            from diffanon.leakage import pattern_importance, top_risk_spans
            report = {
                "source": str(args.source),
                "predicted_speaker": leakage_metadata["speakers"][int(logits.argmax(-1)[0])],
                "attribution_target": leakage_metadata["speakers"][int(selected[0])],
                "pattern_importance": pattern_importance(attribution),
                "top_risk_spans": top_risk_spans(
                    risk[0].amax(dim=-1),
                    int(extraction.get("hop_length", 320)) / codec.cfg.sample_rate,
                ),
                "mean_prosody_gate": float(prosody_gate.mean()),
                "mean_duration_gate": float(rhythm_gate[..., 0].mean()),
                "mean_pause_gate": float(rhythm_gate[..., 1].mean()),
            }
            args.leakage_report.parent.mkdir(parents=True, exist_ok=True)
            args.leakage_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"leakage gates: prosody={prosody_gate.mean().item():.3f}, "
              f"duration={rhythm_gate[..., 0].mean().item():.3f}, "
              f"pause={rhythm_gate[..., 1].mean().item():.3f}")
    within_guidance = rhythm_guidance = None
    prosody_guidance = args.prosody_guidance
    if hierarchy:
        within_guidance = 1.0 if args.within_guidance is None else args.within_guidance
        rhythm_guidance = 0.0 if args.rhythm_guidance is None else args.rhythm_guidance
        prosody_guidance = None
    output = system.anonymize(
        source, reference, pooled, prosody_guidance=prosody_guidance,
        within_guidance=within_guidance, rhythm_guidance=rhythm_guidance,
        speaker_guidance=args.speaker_guidance, steps=args.steps, generator=generator,
        prosody_gate=prosody_gate, rhythm_gate=(rhythm_gate if hierarchy else None),
        **conditions,
    )
    save_wav(args.output, output, codec.cfg.sample_rate)
    print(f"saved {args.output} ({output.numel() / codec.cfg.sample_rate:.2f}s)")


if __name__ == "__main__":
    main()
