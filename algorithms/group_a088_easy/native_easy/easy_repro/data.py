import hashlib
import json
from math import gcd
from pathlib import Path
from random import Random

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

from .model import HOP, RATE


TRAIN_SPLITS = ("train-clean-100", "train-clean-360", "train-other-500")


def read_audio(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"Empty or nonfinite audio: {path}")
    if rate != RATE:
        divisor = gcd(rate, RATE)
        audio = resample_poly(audio, RATE // divisor, rate // divisor)
    return np.ascontiguousarray(audio, dtype=np.float32)


def audio_tensor(audio):
    pad = (-len(audio)) % HOP
    return torch.from_numpy(np.pad(audio, (0, pad)))[None]


def safe_key(key):
    if not key or key in {".", ".."} or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for c in key):
        raise ValueError(f"Invalid utterance ID: {key!r}")
    return key


def read_manifest(path):
    path = Path(path).resolve()
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            safe_key(row["id"])
            row["audio"] = str((path.parent / row["audio"]).resolve())
            if not isinstance(row["speaker"], str) or not row["speaker"]:
                raise ValueError(f"Invalid speaker in {row['id']}")
            rows.append(row)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Empty manifest or repeated IDs: {path}")
    return rows


def write_manifest(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def make_manifest(output, librispeech, libritts, splits, *, limit=None, seed=2025):
    if limit is not None and limit <= 0:
        raise ValueError("Manifest limit must be positive")
    groups = []
    for name, root, ext in (("ls", librispeech, "flac"), ("ltts", libritts, "wav")):
        if root is None:
            continue
        root = Path(root)
        for split in splits:
            paths = sorted((root / split).glob(f"*/*/*.{ext}"))
            if not paths:
                raise ValueError(f"No {ext} files found in {root / split}")
            groups.append((name, paths))
    if not groups:
        raise ValueError("Supply at least one corpus root")
    population = sum(len(paths) for _, paths in groups)
    sample_size = population if limit is None else min(limit, population)
    rng = Random(seed)
    seen = 0
    rows = []
    for name, paths in groups:
        if sample_size < population:
            # Cumulative quotas allocate exactly sample_size across the groups.
            start_quota = seen * sample_size // population
            seen += len(paths)
            count = seen * sample_size // population - start_quota
            paths = sorted(rng.sample(paths, count))
        for path in paths:
            # LibriTTS uses the LibriSpeech speaker IDs.
            rows.append({"id": safe_key(f"{name}-{path.stem}"),
                         "speaker": str(int(path.parent.parent.name)),
                         "audio": str(path.resolve())})
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate utterances in corpus selection")
    write_manifest(output, rows)
    print(f"Wrote {len(rows)} utterances from {len({row['speaker'] for row in rows})} speakers")


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


class TrainingData(Dataset):
    def __init__(self, manifest, cache, segment, seed, *, boundary_crop_fraction=0.0):
        self.rows = read_manifest(manifest)
        self.cache = Path(cache)
        self.metadata = json.loads((self.cache / "metadata.json").read_text(encoding="utf-8"))
        self.manifest_hash = fingerprint(self.rows)
        if self.metadata["manifest"] != self.manifest_hash:
            raise ValueError("Teacher cache and training manifest differ")
        self.speakers = {spk: idx for idx, spk in enumerate(sorted({row["speaker"] for row in self.rows}))}
        self.segment = segment
        self.seed = seed
        if not 0 <= boundary_crop_fraction <= 1:
            raise ValueError("Boundary crop fraction must be between 0 and 1")
        self.boundary_crop_fraction = boundary_crop_fraction
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        audio = read_audio(row["audio"])
        with np.load(self.cache / f"{row['id']}.npz", allow_pickle=False) as features:
            if int(features["samples"]) != len(audio):
                raise ValueError(f"Audio length changed after feature extraction: {row['id']}")
            rng = np.random.default_rng([self.seed, self.epoch, index])
            last_start = max(0, (len(audio) - self.segment) // HOP)
            start = int(rng.integers(last_start + 1))
            if self.boundary_crop_fraction and rng.random() < self.boundary_crop_fraction:
                # Round up at the end so the last real sample is included before padding.
                tail_start = max(0, (len(audio) - self.segment + HOP - 1) // HOP)
                start = tail_start if rng.integers(2) else 0
            frames = self.segment // HOP
            token = features["semantic"][start:start + frames].astype(np.int64)
            emotion = features["emotion"][start:start + frames].astype(np.float32)
        audio = audio[start * HOP:start * HOP + self.segment]
        length = len(audio)
        if len(token) != len(emotion) or len(token) != (length + HOP - 1) // HOP:
            raise ValueError(f"Teacher frame mismatch: {row['id']}")
        audio = np.pad(audio, (0, self.segment - length))
        token = np.pad(token, (0, frames - len(token)))
        emotion = np.pad(emotion, ((0, frames - len(emotion)), (0, 0)))
        return audio, length, self.speakers[row["speaker"]], token, emotion
