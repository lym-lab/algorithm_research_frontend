"""Evaluate a toy DiffAnon run on held-out synthetic utterances.

Outputs local diagnostic values only; this does not implement the official
VoicePrivacy ASV/ASR/SER evaluation protocol.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from diffanon.audio import load_wav, prosody_observations, save_wav
from diffanon.alignment import (canonicalize_word_timing, frame_alignment_features,
                                get_alignment, phone_vocab_identity,
                                read_jsonl_alignments)
from diffanon.codec import CodecConfig, SpeechCodec
from diffanon.data import manifest_path
from diffanon.model import DiffAnon, DiffAnonConfig
from diffanon.mpm import MPMConfig, MaskedProsodyModel
from diffanon.speaker import (SpeakerEncoder, SpeakerEncoderConfig,
                              SpeakerTrainingHead)
from diffanon.system import DiffAnonSystem


def load_component(path: Path, cls, config_cls):
    checkpoint = torch.load(path, map_location="cpu")
    model = cls(config_cls(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def f0_correlation(source: torch.Tensor, output: torch.Tensor, hop: int) -> float | None:
    a = prosody_observations(source, hop_length=hop)[0]
    b = prosody_observations(output, hop_length=hop)[0]
    frames = min(a.shape[0], b.shape[0])
    mask = (a[:frames, 2] > 0.5) & (b[:frames, 2] > 0.5)
    if int(mask.sum()) < 2:
        return None
    x, y = (x.double().numpy() for x in (a[:frames, 0][mask], b[:frames, 0][mask]))
    if np.ptp(x) < 1e-8 or np.ptp(y) < 1e-8:
        return None
    correlation = float(np.corrcoef(x, y)[0, 1])
    return correlation if np.isfinite(correlation) else None


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True,
                   help="synthetic experiment root with corpus and checkpoints")
    p.add_argument("--source-speaker", default="spk00")
    p.add_argument("--pseudo-speaker", default="spk01")
    p.add_argument("--utterance", type=int, default=0)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--guidance", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    p.add_argument("--within-guidance", type=float, default=1.0)
    p.add_argument("--rhythm-guidance", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    args = p.parse_args()
    if args.steps < 1 or not all(np.isfinite(args.guidance)):
        p.error("steps must be positive and guidance weights finite")
    torch.set_num_threads(2)
    root = args.root
    codec, _ = load_component(root / "codec.pt", SpeechCodec, CodecConfig)
    mpm, _ = load_component(root / "mpm.pt", MaskedProsodyModel, MPMConfig)
    speaker, speaker_ckpt = load_component(
        root / "speaker.pt", SpeakerEncoder, SpeakerEncoderConfig,
    )
    diffusion_ckpt = torch.load(root / "diffusion.pt", map_location="cpu")
    diffusion_cfg = DiffAnonConfig(**diffusion_ckpt["config"])
    diffusion = DiffAnon(diffusion_cfg)
    diffusion.load_state_dict(diffusion_ckpt["model"])
    diffusion.eval()
    system = DiffAnonSystem(codec, mpm, speaker, diffusion).eval()
    hierarchical = diffusion_cfg.phone_vocab_size > 0 or diffusion_cfg.rhythm_dim > 0
    alignment_records = None
    phone_vocab = None
    if hierarchical:
        alignment_records = read_jsonl_alignments(root / "corpus" / "valid_alignments.jsonl")
        phone_vocab = json.loads((root / "corpus" / "phone_vocab.json").read_text(encoding="utf-8"))
        phone_vocab = {str(key): int(value) for key, value in phone_vocab.items()}
        if phone_vocab_identity(phone_vocab) != diffusion_cfg.phone_vocab_id:
            p.error("corpus phone vocabulary does not match the diffusion checkpoint")
        if diffusion_cfg.ssl_dim > 0:
            p.error("synthetic evaluator does not load SSL models; use infer.py with cached `ssl` features")

    valid_manifest = root / "corpus" / "valid.tsv"
    valid_rows = [line.split("\t", 2) for line in
                  valid_manifest.read_text(encoding="utf-8").splitlines()
                  if line.strip() and not line.lstrip().startswith("#")]
    if not valid_rows:
        p.error("validation manifest is empty")
    valid_rows = [[str(manifest_path(valid_manifest, path)), sid, *extra]
                  for path, sid, *extra in valid_rows]
    speaker_to_id = speaker_ckpt["speaker_to_id"]
    head = SpeakerTrainingHead(speaker.cfg.embedding_dim, len(speaker_to_id))
    head.load_state_dict(speaker_ckpt["head"])
    head.eval()
    correct = 0
    with torch.no_grad():
        for path, speaker_id, *_ in valid_rows:
            wave = load_wav(path)[None]
            prediction = int(head(speaker(wave)).argmax(dim=-1).item())
            correct += prediction == speaker_to_id[speaker_id]
    speaker_accuracy = correct / max(len(valid_rows), 1)

    with np.load(root / "pseudo_pool.npz", allow_pickle=False) as z:
        pool = dict(zip(z["speaker_ids"].tolist(), torch.from_numpy(z["speakers"])))
    if args.pseudo_speaker not in pool or args.pseudo_speaker == args.source_speaker:
        p.error("choose a different pseudo-speaker present in the training pool")
    pseudo = pool[args.pseudo_speaker]

    source_row = next(row for row in valid_rows
                      if row[1] == args.source_speaker and
                      Path(row[0]).stem.endswith(f"utt{args.utterance:03d}"))
    ref_row = next(row for row in valid_rows
                   if row[1] == args.pseudo_speaker and
                   Path(row[0]).stem.endswith(f"utt{args.utterance:03d}"))
    source, reference = load_wav(source_row[0]), load_wav(ref_row[0])
    with torch.no_grad():
        source_embedding = speaker(source[None])[0]
    pseudo_cosine = float(F.cosine_similarity(source_embedding, pseudo, dim=0).detach())

    output_dir = root / "anonymous"
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = output_dir / f"source_{args.source_speaker}.wav"
    codec_path = output_dir / f"codec_only_{args.source_speaker}.wav"
    save_wav(source_path, source, codec.cfg.sample_rate)
    reconstruction = codec.decode(codec.encode(source[None])["full"], source.numel())[0]
    save_wav(codec_path, reconstruction, codec.cfg.sample_rate)
    results = {
        "note": "Synthetic-corpus diagnostics only; not official VoicePrivacy metrics.",
        "speaker_validation_accuracy": speaker_accuracy,
        "speaker_validation_count": len(valid_rows),
        "source_speaker": args.source_speaker,
        "pseudo_speaker": args.pseudo_speaker,
        "source_pseudo_cosine": pseudo_cosine,
        "source_wav": source_path.relative_to(root).as_posix(),
        "codec_only_wav": codec_path.relative_to(root).as_posix(),
        "ddim_steps": args.steps,
        "seed": args.seed,
        "guidance": {},
    }
    with torch.no_grad():
        source_codec = codec.encode(source[None])["semantic"][0]
        guidance_values = args.rhythm_guidance if hierarchical else args.guidance
        aligned = hierarchy_conditions(source_row[0], valid_manifest, codec, alignment_records,
                                       phone_vocab) if hierarchical else {}
        for weight in guidance_values:
            generator = torch.Generator(device="cpu").manual_seed(args.seed)
            if hierarchical:
                anonymous = system.anonymize(
                    source, pseudo_speaker=pseudo, prosody_guidance=None,
                    within_guidance=args.within_guidance, rhythm_guidance=weight,
                    steps=args.steps, generator=generator, **aligned,
                )
            else:
                anonymous = system.anonymize(
                    source, pseudo_speaker=pseudo, prosody_guidance=weight,
                    steps=args.steps, generator=generator,
                )
            path = output_dir / f"anon_{args.source_speaker}_{args.pseudo_speaker}_w{weight:g}.wav"
            save_wav(path, anonymous, codec.cfg.sample_rate)
            anonymous_embedding = speaker(anonymous[None])[0]
            anonymous_codec = codec.encode(anonymous[None])["semantic"][0]
            frame_count = min(source_codec.shape[0], anonymous_codec.shape[0])
            semantic_cosine = F.cosine_similarity(
                source_codec[:frame_count], anonymous_codec[:frame_count], dim=-1,
            ).mean()
            results["guidance"][str(weight)] = {
                "wav": path.relative_to(root).as_posix(),
                "speaker_similarity_to_source": float(
                    F.cosine_similarity(source_embedding, anonymous_embedding, dim=0)
                ),
                "speaker_similarity_to_pseudo_reference": float(
                    F.cosine_similarity(speaker(reference[None])[0], anonymous_embedding, dim=0)
                ),
                "semantic_frame_cosine_to_source": float(semantic_cosine),
                "normalized_log_f0_contour_correlation": f0_correlation(
                    source, anonymous, mpm.cfg.hop_length,
                ),
                "samples": int(anonymous.numel()),
            }
    results["held_out"] = sweep(system, pool, valid_rows, args.steps, args.seed,
                                guidance_values, hierarchical, valid_manifest,
                                alignment_records, phone_vocab, args.within_guidance)
    report = json.dumps(results, indent=2, allow_nan=False)
    (root / "synthetic_metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


def hierarchy_conditions(path, manifest, codec, records, vocab):
    if records is None or vocab is None:
        return {}
    source = load_wav(path)
    frames = codec.encode(source[None])["semantic"].shape[1]
    source_alignment = get_alignment(records, path, manifest)
    duration = source.numel() / codec.cfg.sample_rate
    record = canonicalize_word_timing(source_alignment, duration)
    aligned = frame_alignment_features(record, frames, duration, vocab)
    result = {key: torch.from_numpy(value)[None] for key, value in aligned.items()}
    result["alignment"] = source_alignment
    return result


def sweep(system, pool, valid_rows, steps: int, seed: int, weights: list[float],
          hierarchical: bool, manifest, alignment_records, phone_vocab,
          within_guidance: float) -> dict:
    """One non-self target per utterance; use the same initial noise for all weights."""
    speaker, codec = system.speaker_encoder, system.codec
    ids = sorted(pool)
    weights = list(dict.fromkeys([0.0, *weights]))
    records: dict[str, list[dict]] = {str(w): [] for w in weights}
    controls = []

    def compare(wave, embedding, semantic, source, target):
        out_embedding = speaker(wave[None])[0]
        out_semantic = codec.encode(wave[None])["semantic"][0]
        return {
            "source_cosine": F.cosine_similarity(out_embedding, embedding, dim=0).item(),
            "target_pool_cosine": F.cosine_similarity(out_embedding, target, dim=0).item(),
            "semantic_cosine": F.cosine_similarity(out_semantic, semantic, dim=-1).mean().item(),
            "f0_correlation": f0_correlation(source, wave, system.mpm.cfg.hop_length),
        }

    for i, (path, sid, *_) in enumerate(valid_rows):
        target = pool[ids[(ids.index(sid) + 1) % len(ids)]]
        source = load_wav(path)
        embedding = speaker(source[None])[0]
        encoded = codec.encode(source[None])
        semantic = encoded["semantic"][0]
        reconstruction = codec.decode(encoded["full"], source.numel())[0]
        controls.append({
            **compare(reconstruction, embedding, semantic, source, target),
            "snr_db": float(10 * torch.log10(source.square().mean() /
                                             (reconstruction - source).square().mean().clamp_min(1e-9))),
        })
        for weight in weights:
            if hierarchical:
                aligned = hierarchy_conditions(path, manifest, codec,
                                               alignment_records, phone_vocab)
                wave = system.anonymize(
                    source, pseudo_speaker=target, prosody_guidance=None,
                    within_guidance=within_guidance, rhythm_guidance=weight, steps=steps,
                    generator=torch.Generator().manual_seed(seed + i), **aligned,
                )
            else:
                wave = system.anonymize(
                    source, pseudo_speaker=target, prosody_guidance=weight, steps=steps,
                    generator=torch.Generator().manual_seed(seed + i),
                )
            if wave.shape != source.shape or not torch.isfinite(wave).all():
                raise RuntimeError(f"invalid output for {path} at guidance {weight}")
            if weight == 0.0:
                baseline = wave
            records[str(weight)].append({
                **compare(wave, embedding, semantic, source, target),
                "rms_delta_vs_weight_zero": (wave - baseline).square().mean().sqrt().item(),
            })

    def summarize(rows: list[dict]) -> dict:
        result = {}
        for key in rows[0]:
            values = [row[key] for row in rows if row[key] is not None]
            result[key] = float(np.mean(values)) if values else None
            if key == "f0_correlation":
                result["f0_valid_count"] = len(values)
        return result

    guidance = {}
    for weight, rows in records.items():
        summary = summarize(rows)
        pairs = [(a["f0_correlation"], b["f0_correlation"])
                 for a, b in zip(rows, records["0.0"])
                 if a["f0_correlation"] is not None and b["f0_correlation"] is not None]
        summary["paired_f0_count_vs_weight_zero"] = len(pairs)
        summary["paired_f0_delta_vs_weight_zero"] = (
            float(np.mean([a - b for a, b in pairs])) if pairs else None
        )
        guidance[weight] = summary
    return {"utterances": len(valid_rows), "codec_only": summarize(controls),
            "guidance": guidance}


if __name__ == "__main__":
    main()
