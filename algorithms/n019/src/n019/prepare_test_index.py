#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            records.append(row)
    return records


def require_text(row: dict, field: str, *, source: Path, line: int) -> str:
    value = str(row.get(field, "")).strip()
    if not value:
        raise ValueError(f"Missing {field} at {source}:{line}")
    return value


def duration_seconds(row: dict) -> float:
    if "seconds" in row:
        value = float(row["seconds"])
    elif "samples_used" in row and "sample_rate" in row:
        value = float(row["samples_used"]) / float(row["sample_rate"])
    else:
        raise ValueError(
            "Each unit record needs seconds or samples_used plus sample_rate"
        )
    if value <= 0:
        raise ValueError(f"Invalid duration: {value}")
    return value


def build_dataset(records_path: Path, output_dir: Path, *,
                  expected_count: int | None = None, expected_speakers: int | None = None) -> dict:
    records = read_records(records_path)
    if not records:
        raise ValueError(f"No records found in {records_path}")

    seen_ids: set[str] = set()
    wav_rows: list[str] = []
    text_rows: list[str] = []
    utt2spk_rows: list[str] = []
    utt2dur_rows: list[str] = []
    speaker_utterances: defaultdict[str, list[str]] = defaultdict(list)
    speaker_gender: dict[str, str] = {}
    audio_bytes = 0

    for line_number, row in enumerate(records, 1):
        utterance_id = require_text(
            row, "id", source=records_path, line=line_number
        )
        if utterance_id in seen_ids:
            raise ValueError(f"Duplicate utterance ID: {utterance_id}")
        seen_ids.add(utterance_id)

        audio = Path(
            require_text(row, "audio", source=records_path, line=line_number)
        ).resolve()
        if not audio.is_file():
            raise FileNotFoundError(
                f"Missing source audio at {records_path}:{line_number}: {audio}"
            )
        audio_bytes += audio.stat().st_size

        speaker = require_text(
            row, "speaker", source=records_path, line=line_number
        )
        text = require_text(
            row, "text", source=records_path, line=line_number
        )
        gender = str(row.get("gender", "")).strip().lower()
        if gender not in {"f", "m"}:
            raise ValueError(
                f"Invalid or missing gender at {records_path}:{line_number}: "
                f"{gender!r}"
            )
        previous_gender = speaker_gender.setdefault(speaker, gender)
        if previous_gender != gender:
            raise ValueError(
                f"Inconsistent gender for speaker {speaker}: "
                f"{previous_gender} != {gender}"
            )

        seconds = duration_seconds(row)
        wav_rows.append(f"{utterance_id} {audio}")
        text_rows.append(f"{utterance_id} {text}")
        utt2spk_rows.append(f"{utterance_id} {speaker}")
        utt2dur_rows.append(f"{utterance_id} {seconds:.3f}")
        speaker_utterances[speaker].append(utterance_id)

    if expected_count is not None and len(records) != expected_count:
        raise ValueError(f"Expected {expected_count} utterances, got {len(records)}")
    if expected_speakers is not None and len(speaker_utterances) != expected_speakers:
        raise ValueError(f"Expected {expected_speakers} speakers, got {len(speaker_utterances)}")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "wav.scp": wav_rows,
        "text": text_rows,
        "utt2spk": utt2spk_rows,
        "utt2dur": utt2dur_rows,
        "spk2utt": [
            f"{speaker} {' '.join(utterances)}"
            for speaker, utterances in sorted(speaker_utterances.items())
        ],
        "spk2gender": [
            f"{speaker} {speaker_gender[speaker]}"
            for speaker in sorted(speaker_gender)
        ],
    }
    for name, lines in outputs.items():
        (output_dir / name).write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )

    summary = {
        "source_records": str(records_path.resolve()),
        "output_dir": str(output_dir.resolve()),
        "utterances": len(records),
        "speakers": len(speaker_utterances),
        "audio_bytes": audio_bytes,
    }
    (output_dir / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-count", type=int, default=1934)
    parser.add_argument("--expected-speakers", type=int, default=40)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_dataset(
        Path(args.source_manifest),
        Path(args.output_dir),
        expected_count=args.expected_count,
        expected_speakers=args.expected_speakers,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
