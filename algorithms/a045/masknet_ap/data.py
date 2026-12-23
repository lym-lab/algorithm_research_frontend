"""Deterministic speaker-disjoint splits and audio loading for MaskNet Phase 0/1.

Only the 30 calibration speakers (300 clean dev-clean clips) are partitioned
into train / validation / calibration.  The 10 existing test speakers and their
130 test clips are sealed and are never loaded here.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

SR = 16000
REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "data/bench/manifest.json"
SPLIT_TAG = "a045-masknet-phase01-split-v1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rank_key(tag: str, *parts: object) -> str:
    body = "|".join([tag, *(str(p) for p in parts)])
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _sample_meta(record: dict) -> dict:
    return {
        "id": record["id"],
        "speaker_id": int(record["speaker_id"]),
        "gender": record["gender"],
        "utterance_id": record["utterance_id"],
        "wav_relative_path": record["wav_relative_path"],
        "wav_sha256": record["wav_sha256"],
        "duration_sec": float(record["wav_duration_sec"]),
    }


def _verify_hashes(samples: list[dict]) -> int:
    for item in samples:
        path = REPO / "data/bench" / item["wav_relative_path"]
        if not path.exists():
            raise FileNotFoundError(path)
        if sha256_file(path) != item["wav_sha256"]:
            raise RuntimeError(f"wav hash mismatch: {path}")
    return len(samples)


def build_split(manifest_path: Path = MANIFEST,
                tag: str = SPLIT_TAG) -> dict:
    manifest = json.loads(manifest_path.read_text())
    calibration = manifest["samples"]["calibration_negative"]
    if len(calibration) != 300:
        raise RuntimeError(f"expected 300 calibration clips, got {len(calibration)}")

    by_gender: dict[str, dict[int, list[dict]]] = {"M": defaultdict(list), "F": defaultdict(list)}
    for record in calibration:
        by_gender[record["gender"]][int(record["speaker_id"])].append(record)
    for gender, groups in by_gender.items():
        if len(groups) != 15:
            raise RuntimeError(f"expected 15 {gender} calibration speakers, got {len(groups)}")
        for speaker, records in groups.items():
            if len(records) != 10:
                raise RuntimeError(f"speaker {speaker} has {len(records)} calibration clips")

    assignment: dict[int, str] = {}
    splits = {"train": [], "validation": [], "calibration": []}
    speakers = {"train": [], "validation": [], "calibration": []}
    for gender in ("M", "F"):
        ordered = sorted(
            by_gender[gender],
            key=lambda sid: _rank_key(tag, "speaker", gender, sid),
        )
        for sid in ordered[:10]:
            assignment[sid] = "train"
        for sid in ordered[10:12]:
            assignment[sid] = "validation"
        for sid in ordered[12:]:
            assignment[sid] = "calibration"

    for record in calibration:
        split_name = assignment[int(record["speaker_id"])]
        splits[split_name].append(_sample_meta(record))

    for split_name, records in splits.items():
        records.sort(key=lambda r: (r["speaker_id"], r["id"]))
        speakers[split_name] = sorted({r["speaker_id"] for r in records})

    train_speakers = sorted(speakers["train"])
    phase1_speakers: list[int] = []
    for gender in ("M", "F"):
        ranked = sorted(
            (sid for sid in train_speakers
             if next(r for r in splits["train"] if r["speaker_id"] == sid)["gender"] == gender),
            key=lambda sid: _rank_key(tag, "phase1-speaker", gender, sid),
        )
        phase1_speakers.extend(ranked[:2])
    phase1_speakers.sort()

    phase1_batch = []
    for sid in phase1_speakers:
        candidates = [r for r in splits["train"]
                      if r["speaker_id"] == sid and r["duration_sec"] >= 4.0]
        if not candidates:
            raise RuntimeError(f"no >=4 s clip for phase-1 speaker {sid}")
        chosen = min(candidates, key=lambda r: _rank_key(tag, "phase1-clip", r["id"]))
        phase1_batch.append(chosen)
    phase1_batch.sort(key=lambda r: (r["speaker_id"], r["id"]))

    test_records = manifest["samples"]["test"] + manifest["samples"]["test_negative"]
    test_ids = sorted(r["id"] for r in test_records)
    test_speakers = sorted({int(r["speaker_id"]) for r in test_records})
    all_cal_speakers = set(speakers["train"]) | set(speakers["validation"]) | set(speakers["calibration"])
    if set(test_speakers) & all_cal_speakers:
        raise RuntimeError("test speakers overlap calibration speakers")

    all_train_val_cal_ids = {r["id"] for s in splits.values() for r in s}
    if set(test_ids) & all_train_val_cal_ids:
        raise RuntimeError("test clip IDs overlap train/val/calibration")
    held_out_ids = {r["id"] for r in splits["validation"] + splits["calibration"]}
    if set(r["id"] for r in phase1_batch) & held_out_ids:
        raise RuntimeError("phase-1 batch overlaps validation/calibration")

    verified = sum(_verify_hashes(splits[name]) for name in ("train", "validation", "calibration"))
    if verified != 300:
        raise RuntimeError(f"verified {verified} wavs, expected 300")

    return {
        "schema": "a045.masknet_ap.split.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tag": tag,
        "identity": "A045 independent reimplementation; not the authors' MaskNet",
        "source_manifest": str(manifest_path.relative_to(REPO)),
        "source_manifest_sha256": sha256_file(manifest_path),
        "split_rule": (
            "Within each gender, 15 calibration speakers are ranked by "
            "SHA256(tag|speaker|gender|speaker_id); first 10 -> train, next 2 -> "
            "validation, last 3 -> calibration.  Phase-1 batch: within train, "
            "rank by SHA256(tag|phase1-speaker|gender|speaker_id), take first 2 "
            "per gender; within each speaker take the lowest-ranked clip of at "
            "least 4 s.  Crops are fixed 4 s centre crops."
        ),
        "counts": {
            "train_speakers": len(speakers["train"]),
            "train_clips": len(splits["train"]),
            "validation_speakers": len(speakers["validation"]),
            "validation_clips": len(splits["validation"]),
            "calibration_speakers": len(speakers["calibration"]),
            "calibration_clips": len(splits["calibration"]),
            "test_speakers_sealed": len(test_speakers),
            "test_positives_sealed": len(manifest["samples"]["test"]),
            "test_negatives_sealed": len(manifest["samples"]["test_negative"]),
        },
        "speakers": speakers,
        "splits": splits,
        "phase1_batch": phase1_batch,
        "phase1_validation": splits["validation"],
        "test_sealed": {
            "used": False,
            "speakers": test_speakers,
            "n_positives": len(manifest["samples"]["test"]),
            "n_negatives": len(manifest["samples"]["test_negative"]),
            "ids_sha256": hashlib.sha256(
                "\n".join(test_ids).encode("utf-8")
            ).hexdigest(),
        },
        "audit": {
            "speaker_sets_disjoint": True,
            "sample_ids_disjoint": True,
            "test_used_in_train_val_calibration": False,
            "calibration_used_in_phase1": False,
            "wav_hashes_verified": verified,
        },
    }


def verify_split_file(split_path: Path, expected: dict) -> None:
    existing = json.loads(split_path.read_text())
    for key in ("tag", "source_manifest_sha256", "counts", "speakers"):
        if existing.get(key) != expected.get(key):
            raise RuntimeError(f"existing split differs on {key}: {split_path}")
    for key in ("train", "validation", "calibration"):
        old_ids = [r["id"] for r in existing["splits"][key]]
        new_ids = [r["id"] for r in expected["splits"][key]]
        if old_ids != new_ids:
            raise RuntimeError(f"existing split differs on {key} sample IDs")
    if [r["id"] for r in existing["phase1_batch"]] != [r["id"] for r in expected["phase1_batch"]]:
        raise RuntimeError("existing split differs on phase-1 batch")


def load_wave_record(record: dict, crop_seconds: float = 4.0,
                     center: bool = True) -> torch.Tensor:
    path = REPO / "data/bench" / record["wav_relative_path"]
    if "test" in record["wav_relative_path"].split("/")[0]:
        raise RuntimeError(f"refusing to load sealed test audio: {path}")
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(audio.mean(axis=1).copy()).view(1, 1, -1)
    if sr != SR:
        x = torchaudio.functional.resample(x, sr, SR)
    n = int(round(crop_seconds * SR))
    if x.shape[-1] > n:
        start = max(0, (x.shape[-1] - n) // 2) if center else 0
        x = x[..., start:start + n]
    elif x.shape[-1] < n:
        x = torch.nn.functional.pad(x, (0, n - x.shape[-1]))
    return x.contiguous()