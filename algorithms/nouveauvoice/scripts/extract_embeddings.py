from __future__ import annotations

import argparse
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.embeddings import CampPlusExtractor


def decode_audio(value):
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return bytes(value["bytes"]), int(value.get("sampling_rate") or 0)
        if value.get("path"):
            waveform, sample_rate = sf.read(str(value["path"]), dtype="float32")
            return waveform, sample_rate
    if isinstance(value, (bytes, bytearray)):
        return bytes(value), 0
    raise TypeError(f"Unsupported audio value: {type(value)!r}")


def prepare_waveform(audio_value) -> tuple[np.ndarray, int]:
    decoded, sample_rate = decode_audio(audio_value)
    if isinstance(decoded, np.ndarray):
        waveform = decoded.astype(np.float32)
    else:
        waveform, sample_rate = sf.read(
            io.BytesIO(decoded),
            dtype="float32",
        )
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    return waveform, int(sample_rate)


def maybe_resample_16k(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    tensor = torch.from_numpy(waveform).float().unsqueeze(0)
    if sample_rate != 16000:
        tensor = torchaudio.functional.resample(tensor, sample_rate, 16000)
    return tensor.squeeze(0).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument(
        "--campplus",
        type=Path,
        default=Path(r"E:\models\cosyvoice2\campplus.onnx"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "campplus_embeddings.npz",
    )
    parser.add_argument("--max-per-speaker", type=int, default=25)
    parser.add_argument("--max-speakers", type=int, default=40)
    parser.add_argument("--min-seconds", type=float, default=1.0)
    parser.add_argument("--max-seconds", type=float, default=8.0)
    parser.add_argument(
        "--demo-audio",
        type=Path,
        default=PROJECT_ROOT / "assets" / "source_libri.wav",
    )
    args = parser.parse_args()

    extractor = CampPlusExtractor(args.campplus)
    parquet_file = pq.ParquetFile(args.parquet)
    per_speaker: Counter[str] = Counter()
    embeddings: list[np.ndarray] = []
    speaker_ids: list[str] = []
    utterance_ids: list[str] = []
    demo_saved = False

    for batch in parquet_file.iter_batches(batch_size=128):
        for row in batch.to_pylist():
            speaker_id = str(row.get("speaker_id", "unknown"))
            if speaker_id not in per_speaker and len(per_speaker) >= args.max_speakers:
                continue
            if per_speaker[speaker_id] >= args.max_per_speaker:
                continue

            try:
                waveform, sample_rate = prepare_waveform(row["audio"])
            except Exception:
                continue
            duration = len(waveform) / max(sample_rate, 1)
            if duration < args.min_seconds:
                continue

            waveform = waveform[: int(sample_rate * args.max_seconds)]
            embedding = extractor.extract_from_waveform(waveform, sample_rate)
            if not np.isfinite(embedding).all():
                continue

            embeddings.append(embedding)
            speaker_ids.append(speaker_id)
            utterance_ids.append(str(row.get("id", len(embeddings))))
            per_speaker[speaker_id] += 1

            if (
                not demo_saved
                and 2.0 <= duration <= 7.0
                and args.demo_audio is not None
            ):
                demo_waveform = maybe_resample_16k(waveform, sample_rate)
                args.demo_audio.parent.mkdir(parents=True, exist_ok=True)
                sf.write(
                    str(args.demo_audio),
                    demo_waveform.astype(np.float32),
                    16000,
                )
                demo_saved = True

            if len(embeddings) % 100 == 0:
                print(
                    f"extracted={len(embeddings)} "
                    f"speakers={len(per_speaker)}",
                    flush=True,
                )

    if not embeddings:
        raise SystemExit("No embeddings extracted.")

    matrix = np.stack(embeddings).astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        embeddings=matrix,
        speaker_ids=np.asarray(speaker_ids),
        utterance_ids=np.asarray(utterance_ids),
    )
    summary = {
        "count": int(matrix.shape[0]),
        "embedding_dim": int(matrix.shape[1]),
        "speakers": int(len(set(speaker_ids))),
        "max_per_speaker": args.max_per_speaker,
        "demo_audio_saved": demo_saved,
    }
    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
