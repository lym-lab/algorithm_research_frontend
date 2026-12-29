"""Compose toy corpus utterances into a dialogue with speaker-specific timing."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from diffanon.audio import load_wav, save_wav
from diffanon.dialogue import pitch_preserving_time_stretch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=Path, required=True,
                   help="output of generate_synthetic_corpus.py")
    p.add_argument("--split", choices=("train", "valid"), default="valid")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--turn-count", type=int, default=8)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    if args.turn_count < 2:
        raise ValueError("turn count must be at least two")
    rows = [line.split("\t") for line in
            (args.corpus / f"{args.split}.tsv").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    alignments = {}
    for line in (args.corpus / f"{args.split}_alignments.jsonl").read_text(
            encoding="utf-8").splitlines():
        record = json.loads(line)
        alignments[Path(record["path"]).name] = record
    grouped: dict[str, list[list[str]]] = defaultdict(list)
    for row in rows:
        grouped[row[1]].append(row)
    speakers = sorted(grouped)
    if len(speakers) < 2:
        raise ValueError("synthetic dialogue needs at least two speakers")
    generator = torch.Generator().manual_seed(args.seed)
    # Deliberately different duration and response habits for verification.
    stretch_profile = (0.82, 1.18, 0.92, 1.12, 0.88, 1.20)
    gap_profile = (0.10, 0.52, 0.18, 0.68, 0.14, 0.44)
    sample_rate = 16_000
    audio: list[torch.Tensor] = []
    turns = []
    cursor = 0
    speaker_offsets = defaultdict(int)
    for index in range(args.turn_count):
        speaker_index = index % min(len(speakers), 4)
        speaker = speakers[speaker_index]
        choices = grouped[speaker]
        row = choices[speaker_offsets[speaker] % len(choices)]
        speaker_offsets[speaker] += 1
        source_path = Path(row[0])
        if not source_path.is_absolute():
            source_path = args.corpus / source_path
        clip = load_wav(source_path, sample_rate)
        scale = stretch_profile[speaker_index]
        target_samples = max(1, round(clip.numel() * scale))
        clip = pitch_preserving_time_stretch(clip, target_samples)
        if index:
            gap = gap_profile[speaker_index]
            silence = torch.zeros(round(gap * sample_rate))
            audio.append(silence)
            cursor += silence.numel()
        start = cursor / sample_rate
        audio.append(clip)
        cursor += clip.numel()
        end = cursor / sample_rate
        alignment = alignments[source_path.name]
        phones = []
        for phone in alignment["phones"]:
            value = dict(phone)
            value["start"] = float(value["start"]) * scale
            value["end"] = float(value["end"]) * scale
            phones.append(value)
        words = []
        for word in alignment["words"]:
            value = dict(word)
            value["start"] = float(value["start"]) * scale
            value["end"] = float(value["end"]) * scale
            words.append(value)
        turns.append({
            "id": f"turn{index:04d}", "start": start, "end": end,
            "speaker": speaker, "text": row[2] if len(row) > 2 else "",
            "phones": phones, "words": words,
        })
    output_audio = args.output.with_suffix(".wav")
    output_turns = args.output.with_suffix(".json")
    output_audio.parent.mkdir(parents=True, exist_ok=True)
    save_wav(output_audio, torch.cat(audio), sample_rate)
    output_turns.write_text(
        json.dumps({"audio": output_audio.name, "turns": turns},
                   indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "audio": str(output_audio), "turns": str(output_turns),
        "turn_count": len(turns), "speakers": len({turn["speaker"] for turn in turns}),
        "seconds": round(cursor / sample_rate, 3),
    }, indent=2))


if __name__ == "__main__":
    main()
