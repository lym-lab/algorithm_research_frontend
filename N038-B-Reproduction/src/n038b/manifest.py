from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Iterable

from scipy.io import wavfile


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deterministic_split(source_id: str, train: int = 29, validation: int = 6, total: int = 41) -> str:
    bucket = int(hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:8], 16) % total
    if bucket < train:
        return "train"
    if bucket < train + validation:
        return "validation"
    return "test"


def inspect_wav(path: Path) -> dict[str, object]:
    sample_rate, data = wavfile.read(path, mmap=True)
    samples = int(data.shape[0])
    channels = 1 if data.ndim == 1 else int(data.shape[1])
    return {
        "sample_rate": int(sample_rate),
        "channels": channels,
        "samples": samples,
        "duration_seconds": samples / float(sample_rate),
        "dtype": str(data.dtype),
    }


def inspect_encoded(path: Path) -> dict[str, object]:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("soundfile is required to inspect compressed input") from exc
    info = sf.info(str(path))
    return {"sample_rate": info.samplerate, "channels": info.channels,
            "samples": info.frames, "duration_seconds": info.duration,
            "dtype": info.subtype}


def iter_sources(raw_root: str | Path) -> Iterable[dict[str, object]]:
    root = Path(raw_root).resolve()
    for path in sorted(p for p in root.rglob("*") if p.suffix.lower() in {".wav", ".mp3"}):
        relative = path.relative_to(root).as_posix()
        parts = relative.split("/")
        category = parts[0] if parts else "unknown"
        source_id = path.stem
        row: dict[str, object] = {
            "source_id": source_id,
            "relative_path": relative,
            "category": category,
            "format": path.suffix.lower().lstrip("."),
            "sha256": sha256_file(path),
            "split": deterministic_split(source_id),
            "status": "needs_ffmpeg" if path.suffix.lower() == ".mp3" else "ready",
            "sample_rate": "",
            "channels": "",
            "samples": "",
            "duration_seconds": "",
            "dtype": "",
        }
        try:
            row.update(inspect_wav(path) if path.suffix.lower() == ".wav" else inspect_encoded(path))
            duration = float(row["duration_seconds"])
            if not (150.0 <= duration <= 540.0):
                row["status"] = "duration_out_of_range"
            elif row["sample_rate"] != 16000 or row["channels"] != 1:
                row["status"] = "needs_conversion"
            else:
                row["status"] = "ready"
        except RuntimeError:
            if path.suffix.lower() == ".wav":
                raise
        yield row


def write_manifest(raw_root: str | Path, output: str | Path) -> list[dict[str, object]]:
    rows = list(iter_sources(raw_root))
    # Freeze an exact 29/6/6 split when the paper-sized 41-source set is present.
    # The hash ordering makes the assignment independent of filesystem order.
    if len(rows) == 41:
        ranked = sorted(rows, key=lambda row: hashlib.sha256(str(row["source_id"]).encode("utf-8")).hexdigest())
        for index, row in enumerate(ranked):
            row["split"] = "train" if index < 29 else "validation" if index < 35 else "test"
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with destination.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows

