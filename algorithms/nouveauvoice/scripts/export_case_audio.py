from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def decode_audio(audio_value: dict) -> tuple:
    data = audio_value.get("bytes")
    if data is None:
        waveform, sample_rate = sf.read(
            audio_value["path"],
            dtype="float32",
        )
        return waveform, int(sample_rate)
    waveform, sample_rate = sf.read(
        io.BytesIO(bytes(data)),
        dtype="float32",
    )
    return waveform, int(sample_rate)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "assets" / "cases",
    )
    parser.add_argument("--num-cases", type=int, default=3)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    file = pq.ParquetFile(args.parquet)
    selected_speakers: set[str] = set()
    cases = []

    for batch in file.iter_batches(batch_size=128):
        for row in batch.to_pylist():
            speaker_id = str(row["speaker_id"])
            if speaker_id in selected_speakers:
                continue
            waveform, sample_rate = decode_audio(row["audio"])
            if waveform.ndim > 1:
                waveform = waveform.mean(axis=1)
            duration = len(waveform) / max(sample_rate, 1)
            if not (2.8 <= duration <= 5.0):
                continue

            tensor = torch.from_numpy(waveform).float().unsqueeze(0)
            if sample_rate != 16000:
                tensor = torchaudio.functional.resample(
                    tensor,
                    sample_rate,
                    16000,
                )
            case_index = len(cases) + 1
            case_id = f"case_{case_index:02d}"
            output_path = args.output_dir / f"{case_id}.wav"
            sf.write(
                str(output_path),
                tensor.squeeze(0).numpy(),
                16000,
            )
            cases.append(
                {
                    "case_id": case_id,
                    "speaker_id": speaker_id,
                    "transcript": str(row.get("text", "")).strip(),
                    "duration_seconds": round(float(len(waveform) / sample_rate), 3),
                    "audio_path": str(output_path),
                }
            )
            selected_speakers.add(speaker_id)
            if len(cases) >= args.num_cases:
                break
        if len(cases) >= args.num_cases:
            break

    metadata_path = args.output_dir / "cases.json"
    metadata_path.write_text(
        json.dumps(cases, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(cases, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
