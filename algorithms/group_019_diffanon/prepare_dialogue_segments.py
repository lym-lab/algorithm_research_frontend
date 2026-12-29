"""Segment an annotated long recording into turn training examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from diffanon.audio import load_wav, save_wav
from diffanon.alignment import scale_alignment_timing
from diffanon.dialogue import (
    DIALOGUE_CONTEXT_ID,
    DialogueTimingConfig,
    DialogueTimingController,
    dialogue_timing_report,
    energy_vad_turns,
    pitch_preserving_time_stretch,
    read_dialogue_turns,
    timing_config_dict,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    segmentation = p.add_mutually_exclusive_group(required=True)
    segmentation.add_argument("--turns", type=Path,
                              help="JSON/JSONL start/end/speaker turn annotations")
    segmentation.add_argument("--auto-vad", action="store_true",
                              help="energy segmentation for a single-speaker recording")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sample-rate", type=int, default=16_000)
    p.add_argument("--duration-strength", type=float, default=0.70)
    p.add_argument("--gap-strength", type=float, default=1.0)
    p.add_argument("--min-stretch", type=float, default=0.80)
    p.add_argument("--max-stretch", type=float, default=1.25)
    p.add_argument("--response-gap", type=float)
    p.add_argument("--continuation-gap", type=float)
    p.add_argument("--normalize-turn-duration", action="store_true",
                   help="write pitch-preserving duration-normalized clips")
    args = p.parse_args()

    waveform = load_wav(args.source, args.sample_rate)
    duration = waveform.numel() / args.sample_rate
    turns = (read_dialogue_turns(args.turns, duration) if args.turns
             else energy_vad_turns(waveform, args.sample_rate))
    cfg = DialogueTimingConfig(
        duration_strength=args.duration_strength, gap_strength=args.gap_strength,
        min_stretch=args.min_stretch, max_stretch=args.max_stretch,
        response_gap=args.response_gap, continuation_gap=args.continuation_gap,
    )
    controlled = DialogueTimingController(cfg).plan(turns)
    turn_dir = args.output / "turns"
    turn_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[str] = []
    contexts: list[dict] = []
    alignments: list[dict] = []
    all_aligned = True
    for index, item in enumerate(controlled):
        start = round(item.source.start * args.sample_rate)
        end = round(item.source.end * args.sample_rate)
        clip = waveform[start:end]
        if args.normalize_turn_duration:
            clip = pitch_preserving_time_stretch(
                clip, round(item.target_duration * args.sample_rate),
            )
        name = f"{index:05d}_{item.source.speaker}_{item.source.turn_id}.wav"
        path = turn_dir / name
        save_wav(path, clip, args.sample_rate)
        relative = path.relative_to(args.output).as_posix()
        manifest_rows.append(
            f"{relative}\t{item.source.speaker}\t{item.source.text}".rstrip()
        )
        contexts.append({
            "path": relative, "context": item.context.tolist(),
            "context_id": DIALOGUE_CONTEXT_ID,
            "conversation": args.source.stem, "turn_id": item.source.turn_id,
        })
        alignment = item.source.alignment()
        if alignment is None:
            all_aligned = False
        else:
            if args.normalize_turn_duration:
                alignment = scale_alignment_timing(alignment, item.stretch)
            alignments.append({"path": relative, "phones": alignment["phones"],
                               "words": alignment["words"]})
    (args.output / "manifest.tsv").write_text(
        "\n".join(manifest_rows) + "\n", encoding="utf-8",
    )
    (args.output / "dialogue_contexts.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in contexts),
        encoding="utf-8",
    )
    alignment_path = args.output / "alignments.jsonl"
    if all_aligned:
        alignment_path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in alignments),
            encoding="utf-8",
        )
    elif alignment_path.exists():
        # Do not leave a stale complete-looking file when an output directory
        # is reused for turns that do not all have hierarchical annotations.
        alignment_path.unlink()
    report = dialogue_timing_report(controlled)
    report.update({
        "source": str(args.source), "sample_rate": args.sample_rate,
        "timing_config": timing_config_dict(cfg),
        "normalized_turn_audio": args.normalize_turn_duration,
        "alignment_output": "alignments.jsonl" if all_aligned else None,
    })
    (args.output / "timing_plan.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output), "turns": len(turns),
        "speakers": len({turn.speaker for turn in turns}),
        "source_seconds": round(duration, 3),
        "target_seconds": round(controlled[-1].target_end, 3),
        "alignment_output": all_aligned,
    }, indent=2))


if __name__ == "__main__":
    main()
