"""Long-form, dialogue-aware DiffAnon inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from diffanon.alignment import (canonicalize_word_timing, frame_alignment_features,
                                phone_vocab_identity, warp_frames_to_canonical)
from diffanon.audio import load_wav, save_wav
from diffanon.codec import CodecConfig, SpeechCodec
from diffanon.dialogue import (DIALOGUE_CONTEXT_ID, DIALOGUE_CONTEXT_NAMES,
                               DialogueTimingConfig, DialogueTimingController,
                               assemble_dialogue, chunk_ranges, concatenate_chunks,
                               dialogue_timing_report, energy_vad_turns,
                               read_dialogue_turns, slice_alignment,
                               timing_config_dict)
from diffanon.leakage import (attribute_speaker, build_leakage_gates,
                              extract_prosody_patterns, leakage_configuration_identity,
                              load_leakage_probe, pattern_importance,
                              word_rhythm_features)
from diffanon.model import DiffAnon, DiffAnonConfig
from diffanon.mpm import MPMConfig, MaskedProsodyModel
from diffanon.speaker import SpeakerEncoder, SpeakerEncoderConfig
from diffanon.ssl import extract_ssl_frames, load_ssl_encoder
from diffanon.system import DiffAnonSystem, align_frames


def guidance(value: str) -> float | None:
    return None if value.lower() in {"none", "null", "off"} else float(value)


def load_model(path: Path, cls, config_cls, device: str, checkpoint: bool = False):
    state = torch.load(path, map_location=device)
    model = cls(config_cls(**state["config"])).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return (model, state) if checkpoint else model


def load_pseudo_speakers(args: argparse.Namespace, speakers: list[str],
                         encoder: SpeakerEncoder, dimension: int) \
        -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    mapping: dict[str, torch.Tensor] = {}
    identities: dict[str, str] = {}
    if args.pseudo_pool:
        with np.load(args.pseudo_pool, allow_pickle=False) as data:
            if "speakers" not in data:
                raise KeyError(f"{args.pseudo_pool} is missing `speakers`")
            pool = data["speakers"].astype(np.float32)
            pool_ids = (data["speaker_ids"].astype(str).tolist()
                        if "speaker_ids" in data else [f"pool{index}" for index in range(len(pool))])
        if pool.ndim != 2 or pool.shape[0] == 0 or pool.shape[1] != dimension:
            raise ValueError(f"pseudo pool must be [N,{dimension}]")
        generator = np.random.default_rng(args.seed)
        order = generator.permutation(len(pool)).tolist()
        for index, speaker in enumerate(speakers):
            pool_index = order[index % len(order)]
            mapping[speaker] = torch.from_numpy(pool[pool_index]).to(args.device)
            identities[speaker] = str(pool_ids[pool_index])
    else:
        records = json.loads(args.pseudo_reference_map.read_text(encoding="utf-8"))
        if not isinstance(records, dict):
            raise ValueError("pseudo reference map must be a JSON speaker-to-WAV object")
        missing = set(speakers) - set(records)
        if missing:
            raise ValueError(f"pseudo reference map is missing speakers: {sorted(missing)}")
        for speaker in speakers:
            path = Path(str(records[speaker]))
            if not path.is_absolute():
                path = args.pseudo_reference_map.parent / path
            waveform = load_wav(path, encoder.cfg.sample_rate).to(args.device)
            with torch.no_grad():
                mapping[speaker] = encoder(waveform[None])[0]
            identities[speaker] = str(path)
    return mapping, identities


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True, help="long mono conversation WAV")
    segmentation = p.add_mutually_exclusive_group(required=True)
    segmentation.add_argument("--turns", type=Path,
                              help="JSON/JSONL start/end/speaker annotations")
    segmentation.add_argument("--auto-vad", action="store_true",
                              help="single-speaker energy VAD; not speaker diarization")
    pseudo = p.add_mutually_exclusive_group(required=True)
    pseudo.add_argument("--pseudo-pool", type=Path)
    pseudo.add_argument("--pseudo-reference-map", type=Path,
                        help="JSON mapping each source speaker to a reference WAV")
    p.add_argument("--codec", type=Path, required=True)
    p.add_argument("--mpm", type=Path, required=True)
    p.add_argument("--speaker", type=Path, required=True)
    p.add_argument("--diffusion", type=Path, required=True)
    p.add_argument("--phone-vocab", type=Path,
                   help="required for a hierarchical checkpoint; turns must contain phones/words")
    p.add_argument("--ssl-model", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--report", type=Path)
    p.add_argument("--prosody-guidance", type=guidance, default=1.0)
    p.add_argument("--within-guidance", type=float, default=None)
    p.add_argument("--rhythm-guidance", type=float, default=None)
    p.add_argument("--speaker-guidance", type=guidance, default=None)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-turn-seconds", type=float, default=15.0)
    p.add_argument("--duration-strength", type=float, default=0.70)
    p.add_argument("--gap-strength", type=float, default=1.0)
    p.add_argument("--min-stretch", type=float, default=0.80)
    p.add_argument("--max-stretch", type=float, default=1.25)
    p.add_argument("--response-gap", type=float)
    p.add_argument("--continuation-gap", type=float)
    p.add_argument("--fade-ms", type=float, default=5.0)
    p.add_argument("--leakage-probe", type=Path)
    p.add_argument("--leakage-method", choices=("integrated_gradients", "grad_x_input"),
                   default="integrated_gradients")
    p.add_argument("--leakage-steps", type=int, default=32)
    p.add_argument("--leakage-threshold", type=float, default=0.5)
    p.add_argument("--leakage-strength", type=float, default=1.0)
    p.add_argument("--preserve-pattern", action="append", default=[])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.max_turn_seconds <= 0 or args.steps <= 0:
        raise ValueError("max turn seconds and diffusion steps must be positive")

    codec = load_model(args.codec, SpeechCodec, CodecConfig, args.device)
    mpm = load_model(args.mpm, MaskedProsodyModel, MPMConfig, args.device)
    speaker_encoder = load_model(args.speaker, SpeakerEncoder,
                                 SpeakerEncoderConfig, args.device)
    diffusion, diffusion_checkpoint = load_model(
        args.diffusion, DiffAnon, DiffAnonConfig, args.device, checkpoint=True,
    )
    system = DiffAnonSystem(codec, mpm, speaker_encoder, diffusion).to(args.device).eval()
    waveform = load_wav(args.source, codec.cfg.sample_rate)
    duration = waveform.numel() / codec.cfg.sample_rate
    turns = (read_dialogue_turns(args.turns, duration) if args.turns
             else energy_vad_turns(waveform, codec.cfg.sample_rate,
                                   max_turn=args.max_turn_seconds))
    timing_cfg = DialogueTimingConfig(
        duration_strength=args.duration_strength, gap_strength=args.gap_strength,
        min_stretch=args.min_stretch, max_stretch=args.max_stretch,
        response_gap=args.response_gap, continuation_gap=args.continuation_gap,
    )
    controlled = DialogueTimingController(timing_cfg).plan(turns)
    source_speakers = sorted({turn.speaker for turn in turns})
    pseudo_speakers, pseudo_identities = load_pseudo_speakers(
        args, source_speakers, speaker_encoder, diffusion.cfg.speaker_dim,
    )

    hierarchy = diffusion.cfg.phone_vocab_size > 0 or diffusion.cfg.rhythm_dim > 0
    vocab: dict[str, int] | None = None
    if hierarchy:
        if args.phone_vocab is None:
            raise SystemExit("hierarchical dialogue inference requires --phone-vocab")
        vocab = {str(key): int(value) for key, value in
                 json.loads(args.phone_vocab.read_text(encoding="utf-8")).items()}
        if phone_vocab_identity(vocab) != diffusion.cfg.phone_vocab_id:
            raise ValueError("phone vocabulary does not match the diffusion checkpoint")
        missing = [turn.turn_id for turn in turns if turn.alignment() is None]
        if missing:
            raise ValueError(f"hierarchical checkpoint needs phones/words for turns: {missing}")
    if diffusion.cfg.dialogue_context_dim not in {0, len(DIALOGUE_CONTEXT_NAMES)}:
        raise ValueError("unsupported dialogue-context dimension in checkpoint")
    if (diffusion.cfg.dialogue_context_dim > 0
            and diffusion.cfg.dialogue_context_id != DIALOGUE_CONTEXT_ID):
        raise ValueError("dialogue-context contract does not match the checkpoint")

    ssl_extractor = ssl_model = None
    if (diffusion.cfg.ssl_dim > 0) != (args.ssl_model is not None):
        raise SystemExit("--ssl-model is required exactly when the checkpoint uses SSL")
    if args.ssl_model:
        ssl_extractor, ssl_model, ssl_dim, model_id = load_ssl_encoder(
            str(args.ssl_model), args.device,
        )
        if ssl_dim != diffusion.cfg.ssl_dim or model_id != diffusion.cfg.ssl_model_id:
            raise ValueError("SSL model does not match the diffusion checkpoint")

    leakage_probe = leakage_metadata = None
    expected_leakage_id = str(diffusion_checkpoint.get("leakage_id", ""))
    if expected_leakage_id and not args.leakage_probe:
        raise SystemExit("checkpoint was trained with leakage gating; provide --leakage-probe")
    if args.leakage_probe:
        leakage_probe, leakage_metadata = load_leakage_probe(args.leakage_probe, args.device)
        leakage_id = leakage_configuration_identity(
            args.leakage_probe, method=args.leakage_method, steps=args.leakage_steps,
            threshold=args.leakage_threshold, strength=args.leakage_strength,
            preserve_patterns=args.preserve_pattern,
        )
        if expected_leakage_id and leakage_id != expected_leakage_id:
            raise ValueError("leakage probe/gate configuration does not match checkpoint")
        if (leakage_metadata.get("extraction", {}).get("uses_word_alignment")
                and not hierarchy):
            raise ValueError("word-rhythm leakage probe requires aligned hierarchical turns")

    within_guidance = rhythm_guidance = None
    prosody_guidance = args.prosody_guidance
    if hierarchy:
        within_guidance = 1.0 if args.within_guidance is None else args.within_guidance
        rhythm_guidance = 0.0 if args.rhythm_guidance is None else args.rhythm_guidance
        prosody_guidance = None

    outputs: list[torch.Tensor] = []
    turn_reports: list[dict[str, Any]] = []
    for turn_index, item in enumerate(controlled):
        source_start = round(item.source.start * codec.cfg.sample_rate)
        source_end = round(item.source.end * codec.cfg.sample_rate)
        source_turn = waveform[source_start:source_end].to(args.device)
        alignment = item.source.alignment()
        word_boundaries = ([float(word["end"]) for word in alignment["words"][:-1]]
                           if alignment is not None else None)
        ranges = chunk_ranges(
            source_turn, codec.cfg.sample_rate, args.max_turn_seconds,
            preferred_boundaries=word_boundaries,
        )
        chunks: list[torch.Tensor] = []
        risk_summaries: list[dict[str, Any]] = []
        for chunk_index, (chunk_start, chunk_end) in enumerate(ranges):
            chunk = source_turn[chunk_start:chunk_end]
            chunk_duration = chunk.numel() / codec.cfg.sample_rate
            chunk_alignment = None
            if alignment is not None:
                chunk_alignment = slice_alignment(
                    alignment, chunk_start / codec.cfg.sample_rate,
                    chunk_end / codec.cfg.sample_rate,
                ) if len(ranges) > 1 else alignment
            encoded = codec.encode(chunk[None])
            frame_count = encoded["semantic"].shape[1]
            conditions: dict[str, Any] = {}
            canonical = None
            if hierarchy:
                assert vocab is not None and chunk_alignment is not None
                canonical = canonicalize_word_timing(chunk_alignment, chunk_duration)
                aligned = frame_alignment_features(canonical, frame_count, chunk_duration, vocab)
                conditions = {
                    key: torch.from_numpy(value).to(args.device)[None]
                    for key, value in aligned.items() if key != "word_ids"
                }
                conditions["phone_ids"] = conditions["phone_ids"].long()
                conditions["word_ids"] = torch.from_numpy(
                    aligned["word_ids"],
                ).to(args.device)[None]
                conditions["alignment"] = chunk_alignment
            if diffusion.cfg.dialogue_context_dim > 0:
                context = torch.from_numpy(item.context).to(args.device)
                conditions["dialogue_context"] = context[None, None].expand(
                    1, frame_count, -1,
                )
            if ssl_model is not None and ssl_extractor is not None:
                ssl = extract_ssl_frames(
                    chunk, codec.cfg.sample_rate, frame_count,
                    ssl_extractor, ssl_model, args.device,
                )
                if hierarchy:
                    ssl = warp_frames_to_canonical(
                        ssl, chunk_alignment, canonical, chunk_duration,
                    )
                conditions["ssl"] = ssl[None]

            prosody_gate = rhythm_gate = None
            if leakage_probe is not None and leakage_metadata is not None:
                extraction = leakage_metadata.get("extraction", {})
                patterns = extract_prosody_patterns(
                    chunk, codec.cfg.sample_rate,
                    int(extraction.get("hop_length", 320)),
                    int(extraction.get("frame_length", 640)),
                )
                if extraction.get("uses_word_alignment"):
                    assert chunk_alignment is not None
                    raw_rhythm = word_rhythm_features(
                        chunk_alignment, patterns.shape[1], chunk_duration,
                    )
                    patterns[..., -2:] = torch.from_numpy(raw_rhythm).to(patterns)
                attribution, selected, logits = attribute_speaker(
                    leakage_probe, patterns, method=args.leakage_method,
                    steps=args.leakage_steps,
                )
                prosody_gate, rhythm_gate, _ = build_leakage_gates(
                    attribution, args.leakage_threshold, args.leakage_strength,
                    args.preserve_pattern,
                )
                prosody_gate = align_frames(
                    prosody_gate[..., None], frame_count,
                )[..., 0]
                rhythm_gate = align_frames(rhythm_gate, frame_count)
                if hierarchy:
                    prosody_gate = warp_frames_to_canonical(
                        prosody_gate[0, :, None], chunk_alignment, canonical,
                        chunk_duration,
                    )[None, :, 0]
                    rhythm_gate = warp_frames_to_canonical(
                        rhythm_gate[0], chunk_alignment, canonical, chunk_duration,
                    )[None]
                risk_summaries.append({
                    "chunk": chunk_index,
                    "probe_target": leakage_metadata["speakers"][int(selected[0])],
                    "probe_confidence": float(logits.softmax(-1).max()),
                    "pattern_importance": pattern_importance(attribution),
                    "mean_prosody_gate": float(prosody_gate.mean()),
                    "mean_duration_gate": float(rhythm_gate[..., 0].mean()),
                    "mean_pause_gate": float(rhythm_gate[..., 1].mean()),
                })
            generator = torch.Generator(device=args.device).manual_seed(
                args.seed + 10_000 * turn_index + chunk_index,
            )
            generated = system.anonymize(
                chunk, pseudo_speaker=pseudo_speakers[item.source.speaker],
                prosody_guidance=prosody_guidance,
                within_guidance=within_guidance, rhythm_guidance=rhythm_guidance,
                speaker_guidance=args.speaker_guidance, steps=args.steps,
                generator=generator, prosody_gate=prosody_gate,
                rhythm_gate=(rhythm_gate if hierarchy else None), **conditions,
            )
            chunks.append(generated.detach().cpu())
        turn_audio = concatenate_chunks(
            chunks, crossfade_samples=round(0.005 * codec.cfg.sample_rate),
        )
        outputs.append(turn_audio)
        turn_reports.append({
            "id": item.source.turn_id, "speaker": item.source.speaker,
            "pseudo_identity": pseudo_identities[item.source.speaker],
            "chunks": len(chunks), "risk": risk_summaries,
        })
        print(f"[{turn_index + 1}/{len(controlled)}] {item.source.turn_id} "
              f"speaker={item.source.speaker} chunks={len(chunks)}")

    result = assemble_dialogue(
        controlled, outputs, codec.cfg.sample_rate, fade_ms=args.fade_ms,
    )
    save_wav(args.output, result, codec.cfg.sample_rate)
    report = dialogue_timing_report(controlled)
    report.update({
        "source": str(args.source), "output": str(args.output),
        "sample_rate": codec.cfg.sample_rate,
        "timing_config": timing_config_dict(timing_cfg),
        "pseudo_speaker_mapping": pseudo_identities,
        "dialogue_context_conditioned": diffusion.cfg.dialogue_context_dim > 0,
        "turn_inference": turn_reports,
    })
    report_path = args.report or args.output.with_suffix(".json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(json.dumps({
        "saved": str(args.output), "report": str(report_path),
        "turns": len(controlled), "speakers": len(source_speakers),
        "source_seconds": round(duration, 3),
        "output_seconds": round(result.numel() / codec.cfg.sample_rate, 3),
    }, indent=2))


if __name__ == "__main__":
    main()
