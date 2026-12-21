"""Manifest-driven LibriTTS subset loader; audio data stays outside Git."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .audio import read_pcm16_mono


class SpeechManifestDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        segment_seconds: float = 1.0,
        sample_rate: int = 24_000,
        random_crop: bool = True,
    ):
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")
        self.data_root = self.manifest_path.parent
        self.segment_samples = round(segment_seconds * sample_rate)
        self.sample_rate = sample_rate
        if not isinstance(random_crop, bool):
            raise ValueError("random_crop must be boolean")
        self.random_crop = random_crop
        if self.segment_samples <= 0:
            raise ValueError("segment_seconds must be positive")
        with self.manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        required = {"path", "speaker_id", "split"}
        if not rows or not required.issubset(rows[0]):
            raise ValueError(f"Manifest must contain columns: {sorted(required)}")
        self.rows = [row for row in rows if row["split"] == split]
        if not self.rows:
            raise ValueError(f"Manifest has no rows for split={split!r}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Tensor | str]:
        row = self.rows[index]
        path = Path(row["path"])
        if not path.is_absolute():
            path = self.data_root / path
        waveform = read_pcm16_mono(path, self.sample_rate)
        if waveform.numel() < self.segment_samples:
            waveform = torch.nn.functional.pad(
                waveform, (0, self.segment_samples - waveform.numel())
            )
        elif waveform.numel() > self.segment_samples:
            max_start = waveform.numel() - self.segment_samples
            start = (
                random.randint(0, max_start)
                if self.random_crop else max_start // 2
            )
            waveform = waveform[start : start + self.segment_samples]
        return {
            "waveform": waveform,
            "path": str(path),
            "speaker_id": row["speaker_id"],
        }
