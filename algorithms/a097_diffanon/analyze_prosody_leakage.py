"""Attribute speaker leakage to F0, energy, pause, and word-rhythm patterns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from diffanon.alignment import get_alignment, read_jsonl_alignments
from diffanon.audio import load_wav
from diffanon.data import manifest_path
from diffanon.leakage import (
    PATTERN_NAMES,
    attribute_speaker,
    build_leakage_gates,
    extract_prosody_patterns,
    load_leakage_probe,
    pattern_importance,
    top_risk_spans,
    word_rhythm_features,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True,
                   help="WAV paths; optional second column is speaker_id")
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--risk-output", type=Path,
                   help="optional directory for per-utterance NPZ risk profiles")
    p.add_argument("--alignments", type=Path,
                   help="optional phone/word JSONL; only word intervals are used")
    p.add_argument("--method", choices=("integrated_gradients", "grad_x_input"),
                   default="integrated_gradients")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--target", choices=("predicted", "label"), default="predicted")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--preserve-pattern", action="append", default=[])
    p.add_argument("--span-threshold", type=float, default=0.6)
    p.add_argument("--top-spans", type=int, default=5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    probe, metadata = load_leakage_probe(args.probe, args.device)
    extraction = metadata.get("extraction", {})
    sample_rate = int(extraction.get("sample_rate", 16_000))
    hop_length = int(extraction.get("hop_length", 320))
    frame_length = int(extraction.get("frame_length", 640))
    speakers = [str(value) for value in metadata["speakers"]]
    speaker_to_id = {speaker: index for index, speaker in enumerate(speakers)}
    records = read_jsonl_alignments(args.alignments) if args.alignments else None
    if metadata.get("extraction", {}).get("uses_word_alignment") and records is None:
        raise SystemExit("this probe was trained with word rhythm; provide --alignments")
    if args.risk_output:
        args.risk_output.mkdir(parents=True, exist_ok=True)
    rows = [line for line in args.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    utterances = []
    correct = labelled = 0
    aggregate = torch.zeros(len(PATTERN_NAMES))
    for index, row in enumerate(rows):
        columns = row.split("\t")
        path = manifest_path(args.manifest, columns[0])
        label = columns[1].strip() if len(columns) > 1 and columns[1].strip() else None
        waveform = load_wav(path, sample_rate).to(args.device)
        patterns = extract_prosody_patterns(
            waveform, sample_rate, hop_length, frame_length,
        )
        if records is not None:
            alignment = get_alignment(records, path, args.manifest)
            rhythm = word_rhythm_features(
                alignment, patterns.shape[1], waveform.numel() / sample_rate,
            )
            patterns[..., -2:] = torch.from_numpy(rhythm).to(patterns)
        target = None
        if args.target == "label":
            if label is None:
                raise ValueError(f"label target requested but {path} has no speaker column")
            if label not in speaker_to_id:
                raise ValueError(f"speaker {label!r} was not seen while training the probe")
            target = torch.tensor([speaker_to_id[label]], device=args.device)
        attribution, selected, logits = attribute_speaker(
            probe, patterns, target=target, method=args.method, steps=args.steps,
        )
        prosody_gate, rhythm_gate, risk = build_leakage_gates(
            attribution, args.threshold, args.strength, args.preserve_pattern,
        )
        probability = logits.softmax(dim=-1)
        predicted_id = int(logits.argmax(dim=-1)[0])
        predicted = speakers[predicted_id]
        if label is not None and label in speaker_to_id:
            labelled += 1
            correct += int(predicted == label)
        importance = pattern_importance(attribution)
        aggregate += torch.tensor([importance[name] for name in PATTERN_NAMES])
        frame_risk = risk[0].amax(dim=-1)
        dominant = sorted(importance.items(), key=lambda item: item[1], reverse=True)
        result = {
            "path": str(path), "label": label, "predicted_speaker": predicted,
            "attribution_target": speakers[int(selected[0])],
            "prediction_confidence": float(probability[0, predicted_id]),
            "pattern_importance": importance,
            "top_patterns": [{"name": name, "share": value}
                             for name, value in dominant[:5]],
            "top_risk_spans": top_risk_spans(
                frame_risk, hop_length / sample_rate, args.span_threshold,
                args.top_spans,
            ),
            "mean_prosody_gate": float(prosody_gate.mean()),
            "mean_duration_gate": float(rhythm_gate[..., 0].mean()),
            "mean_pause_gate": float(rhythm_gate[..., 1].mean()),
        }
        utterances.append(result)
        if args.risk_output:
            np.savez_compressed(
                args.risk_output / f"{index:07d}_{path.stem}.npz",
                patterns=patterns[0].detach().cpu().numpy().astype(np.float32),
                attribution=attribution[0].cpu().numpy().astype(np.float32),
                risk=risk[0].cpu().numpy().astype(np.float32),
                prosody_gate=prosody_gate[0].cpu().numpy().astype(np.float32),
                rhythm_gate=rhythm_gate[0].cpu().numpy().astype(np.float32),
                pattern_names=np.asarray(PATTERN_NAMES), source=np.asarray(str(path)),
                hop_seconds=np.asarray(hop_length / sample_rate, dtype=np.float32),
            )
        print(f"[{index + 1}/{len(rows)}] {path.name}: {predicted}")
    aggregate /= max(len(utterances), 1)
    summary_importance = {name: float(aggregate[index])
                          for index, name in enumerate(PATTERN_NAMES)}
    report = {
        "probe": str(args.probe), "method": args.method, "steps": args.steps,
        "target": args.target, "threshold": args.threshold, "strength": args.strength,
        "preserve_patterns": args.preserve_pattern,
        "probe_accuracy": correct / labelled if labelled else None,
        "labelled_utterances": labelled,
        "aggregate_pattern_importance": summary_importance,
        "aggregate_top_patterns": [
            {"name": name, "share": value}
            for name, value in sorted(summary_importance.items(),
                                      key=lambda item: item[1], reverse=True)[:6]
        ],
        "utterances": utterances,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({"saved": str(args.output), "utterances": len(utterances),
                      "probe_accuracy": report["probe_accuracy"],
                      "top_patterns": report["aggregate_top_patterns"]}, indent=2))


if __name__ == "__main__":
    main()
