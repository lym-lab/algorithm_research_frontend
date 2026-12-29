"""Create DiffAnon Q1/Q1:8/MPM/speaker feature caches from WAV manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from diffanon.audio import load_wav
from diffanon.codec import CodecConfig, SpeechCodec
from diffanon.alignment import (canonicalize_word_timing, center_prosody_within_words,
                                frame_alignment_features, get_alignment,
                                phone_vocab_identity, read_jsonl_alignments,
                                warp_frames_to_canonical)
from diffanon.data import FeatureBundle, manifest_path, save_npz
from diffanon.dialogue import (DIALOGUE_CONTEXT_ID, get_dialogue_context,
                               read_dialogue_contexts)
from diffanon.leakage import (attribute_speaker, build_leakage_gates,
                              leakage_configuration_identity, extract_prosody_patterns,
                              load_leakage_probe, word_rhythm_features)
from diffanon.mpm import MPMConfig, MaskedProsodyModel
from diffanon.speaker import SpeakerEncoder, SpeakerEncoderConfig
from diffanon.system import align_frames
from diffanon.ssl import extract_ssl_frames, load_ssl_encoder


def load_component(path: Path, cls, config_cls, device: str):
    checkpoint = torch.load(path, map_location=device)
    model = cls(config_cls(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True,
                   help="one WAV path per line; extra tab-separated columns are ignored")
    p.add_argument("--codec", type=Path, required=True)
    p.add_argument("--mpm", type=Path, required=True)
    p.add_argument("--speaker", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--alignments", type=Path,
                   help="optional JSONL phone/word intervals in seconds (enables hierarchy)")
    p.add_argument("--phone-vocab", type=Path,
                   help="JSON object mapping phone labels to stable positive integer IDs")
    p.add_argument("--ssl-model", type=Path,
                   help="optional local wav2vec2/HuBERT model directory; never downloads")
    p.add_argument("--leakage-probe", type=Path,
                   help="optional prosody-only speaker probe; gates high-risk patterns")
    p.add_argument("--leakage-method", choices=("integrated_gradients", "grad_x_input"),
                   default="integrated_gradients")
    p.add_argument("--leakage-steps", type=int, default=32)
    p.add_argument("--leakage-threshold", type=float, default=0.5)
    p.add_argument("--leakage-strength", type=float, default=1.0)
    p.add_argument("--preserve-pattern", action="append", default=[])
    p.add_argument("--dialogue-contexts", type=Path,
                   help="optional JSONL path/context records from prepare_dialogue_segments.py")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    codec = load_component(args.codec, SpeechCodec, CodecConfig, args.device)
    mpm = load_component(args.mpm, MaskedProsodyModel, MPMConfig, args.device)
    speaker = load_component(args.speaker, SpeakerEncoder, SpeakerEncoderConfig, args.device)
    alignment_records = read_jsonl_alignments(args.alignments) if args.alignments else None
    phone_vocab = None
    phone_vocab_id = ""
    if args.alignments:
        if args.phone_vocab is None:
            raise SystemExit("--phone-vocab is required with --alignments")
        phone_vocab = json.loads(args.phone_vocab.read_text(encoding="utf-8"))
        if not isinstance(phone_vocab, dict) or any(int(v) <= 0 for v in phone_vocab.values()):
            raise ValueError("phone vocabulary must map labels to positive integer IDs; 0 is reserved")
        phone_vocab = {str(k): int(v) for k, v in phone_vocab.items()}
        phone_vocab_id = phone_vocab_identity(phone_vocab)
    ssl_extractor = ssl_model = None
    ssl_model_id = ""
    if args.ssl_model:
        ssl_extractor, ssl_model, _, ssl_model_id = load_ssl_encoder(str(args.ssl_model), args.device)
    leakage_probe = leakage_metadata = None
    leakage_id = ""
    if args.leakage_probe:
        leakage_probe, leakage_metadata = load_leakage_probe(args.leakage_probe, args.device)
        if leakage_metadata.get("extraction", {}).get("uses_word_alignment") and not alignment_records:
            raise SystemExit("this leakage probe was trained with word rhythm; provide --alignments")
        expected_rate = int(leakage_metadata.get("extraction", {}).get("sample_rate", codec.cfg.sample_rate))
        if expected_rate != codec.cfg.sample_rate:
            raise ValueError("leakage probe sample rate must match the feature codec sample rate")
        leakage_id = leakage_configuration_identity(
            args.leakage_probe, method=args.leakage_method, steps=args.leakage_steps,
            threshold=args.leakage_threshold, strength=args.leakage_strength,
            preserve_patterns=args.preserve_pattern,
        )
    dialogue_contexts = (read_dialogue_contexts(args.dialogue_contexts)
                         if args.dialogue_contexts else None)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = [x for x in args.manifest.read_text(encoding="utf-8").splitlines()
            if x.strip() and not x.lstrip().startswith("#")]
    with torch.no_grad():
        for index, row in enumerate(rows):
            path = manifest_path(args.manifest, row.split("\t")[0])
            wav = load_wav(path, codec.cfg.sample_rate)[None].to(args.device)
            encoded = codec.encode(wav)
            semantic, full = encoded["semantic"], encoded["full"]
            prosody = align_frames(mpm.encode_waveform(wav), semantic.shape[1])
            spk = speaker(wav)
            source_alignment = None
            duration = wav.shape[-1] / codec.cfg.sample_rate
            if alignment_records is not None:
                source_alignment = get_alignment(alignment_records, path, args.alignments)
            prosody_gate = rhythm_gate = None
            if leakage_probe is not None:
                patterns = extract_prosody_patterns(
                    wav[0], codec.cfg.sample_rate,
                    int(leakage_metadata["extraction"].get("hop_length", 320)),
                    int(leakage_metadata["extraction"].get("frame_length", 640)),
                )
                if (source_alignment is not None and
                        leakage_metadata.get("extraction", {}).get("uses_word_alignment")):
                    raw_rhythm = word_rhythm_features(
                        source_alignment, patterns.shape[1], duration,
                    )
                    patterns[..., -2:] = torch.from_numpy(raw_rhythm).to(patterns)
                attribution, _, _ = attribute_speaker(
                    leakage_probe, patterns, method=args.leakage_method,
                    steps=args.leakage_steps,
                )
                prosody_gate, rhythm_gate, _ = build_leakage_gates(
                    attribution, args.leakage_threshold, args.leakage_strength,
                    args.preserve_pattern,
                )
                prosody_gate = align_frames(prosody_gate[..., None], semantic.shape[1])[..., 0]
                rhythm_gate = align_frames(rhythm_gate, semantic.shape[1])
            optional = {}
            target_np = full[0].cpu().numpy().astype(np.float32)
            semantic_np = semantic[0].cpu().numpy().astype(np.float32)
            if alignment_records is not None and phone_vocab is not None:
                assert source_alignment is not None
                alignment = canonicalize_word_timing(source_alignment, duration)
                aligned = frame_alignment_features(
                    alignment, semantic.shape[1], duration, phone_vocab,
                )
                target_np = warp_frames_to_canonical(
                    full[0], source_alignment, alignment, duration,
                ).cpu().numpy().astype(np.float32)
                semantic_np = warp_frames_to_canonical(
                    semantic[0], source_alignment, alignment, duration,
                ).cpu().numpy().astype(np.float32)
                prosody = warp_frames_to_canonical(
                    prosody[0], source_alignment, alignment, duration,
                )
                prosody_np = center_prosody_within_words(
                    prosody.cpu().numpy(), aligned["word_ids"],
                )
                if prosody_gate is not None and rhythm_gate is not None:
                    prosody_gate = warp_frames_to_canonical(
                        prosody_gate[0, :, None], source_alignment, alignment, duration,
                    )[:, 0]
                    rhythm_gate = warp_frames_to_canonical(
                        rhythm_gate[0], source_alignment, alignment, duration,
                    )
                    prosody_np *= prosody_gate.cpu().numpy()[:, None]
                    aligned["rhythm"][:, :2] *= rhythm_gate.cpu().numpy()
                optional.update({key: value for key, value in aligned.items()
                                 if key != "word_ids"})
            else:
                prosody_np = prosody[0].cpu().numpy().astype(np.float32)
                if prosody_gate is not None:
                    prosody_np *= prosody_gate[0].cpu().numpy()[:, None]
            if ssl_model is not None and ssl_extractor is not None:
                ssl = extract_ssl_frames(wav[0], codec.cfg.sample_rate,
                                         semantic.shape[1], ssl_extractor,
                                         ssl_model, args.device)
                if alignment_records is not None and phone_vocab is not None:
                    ssl = warp_frames_to_canonical(ssl, source_alignment, alignment, duration)
                optional["ssl"] = ssl.cpu().numpy().astype(np.float32)
            if dialogue_contexts is not None:
                context = get_dialogue_context(dialogue_contexts, path, args.manifest)
                optional["dialogue_context"] = np.repeat(
                    context[None], semantic.shape[1], axis=0,
                ).astype(np.float32)
            item = FeatureBundle(
                target_np,
                semantic_np,
                prosody_np,
                spk[0].cpu().numpy().astype(np.float32),
                path.stem,
                ssl_model_id=ssl_model_id,
                phone_vocab_id=phone_vocab_id,
                leakage_id=leakage_id,
                dialogue_context_id=(DIALOGUE_CONTEXT_ID if dialogue_contexts is not None else ""),
                **optional,
            )
            # Support non-paper smoke dimensions while enforcing consistency.
            if item.target.shape != item.semantic.shape or item.prosody.shape[0] != item.target.shape[0]:
                raise ValueError(f"unaligned features for {path}")
            save_npz(args.output / f"{index:07d}_{path.stem}.npz", item)
            print(f"[{index + 1}/{len(rows)}] {path.name}")


if __name__ == "__main__":
    main()
