"""Build the A045 next-stage LibriSpeech dev-clean manifest.

This script is deliberately independent of the A045 runtime environment: it
needs pyarrow to read A095's parquet, so run it with the A095 virtualenv.  It
only reads A095 inputs and writes under A045's ``data/bench``.

Selection is pre-registered and content-independent:
  * candidates: 6.0-12.0 s, non-empty transcript, not used by A095;
  * order: SHA256("a045-v1|<split>|<utterance_id>") ascending;
  * test: first 3 candidates for each of the 10 speakers A095 did not evaluate;
  * test negatives: next 10 candidates per test speaker;
  * calibration negatives: first 10 candidates per A095 evaluation speaker.

The 10 test speakers are exactly A095's random-target pool.  They were never
A095 evaluation speakers, but this overlap is recorded rather than hidden.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

REPO = Path("/root/research/A045-reproduction")
A095 = Path("/root/research/A095-reproduction")
DEFAULT_PARQUET = A095 / "work/experiments/downloads/librispeech-validation-clean.parquet"
DEFAULT_SPEAKERS = A095 / "work/experiments/metadata/SPEAKERS.TXT"
DEFAULT_A095_MANIFEST = A095 / "work/experiments/data_formal/manifest.json"
OUT = REPO / "data/bench"

MIN_SECONDS = 6.0
MAX_SECONDS = 12.0
CAL_MAX_SECONDS = 15.0
TEST_PER_SPEAKER = 3
TEST_NEG_PER_SPEAKER = 10
CAL_PER_SPEAKER = 10


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_speakers(path: Path) -> dict[int, dict]:
    meta = {}
    for line in path.read_text().splitlines():
        if line.startswith(";") or not line.strip():
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 5 and parts[0].isdigit():
            sid = int(parts[0])
            meta[sid] = {"gender": parts[1], "subset": parts[2],
                         "minutes": float(parts[3]), "name": parts[4]}
    return meta


def a095_exclusions(path: Path) -> dict:
    data = json.loads(path.read_text())
    eval_rows = data["samples"]
    pool_rows = data.get("target_pool", [])
    return {
        "eval_speakers": {int(r["speaker_id"]) for r in eval_rows},
        "eval_utterances": {r["utterance_id"] for r in eval_rows},
        "target_speakers": {int(r["speaker_id"]) for r in pool_rows},
        "target_utterances": {r["utterance_id"] for r in pool_rows},
        "eval_manifest_sha256": sha256_file(path),
    }


def selection_key(split: str, utterance_id: str) -> str:
    return hashlib.sha256(f"a045-v1|{split}|{utterance_id}".encode()).hexdigest()


def scan_metadata(parquet: Path, wanted_speakers: set[int],
                  speaker_meta: dict[int, dict]) -> dict[int, list[dict]]:
    """First pass: duration/text/path metadata only, no audio retained."""
    by_speaker: dict[int, list[dict]] = defaultdict(list)
    for batch in pq.ParquetFile(parquet).iter_batches(
            batch_size=256, columns=["speaker_id", "id", "text", "file", "audio"]):
        row = batch.to_pydict()
        for sid, uid, text, file_path, audio in zip(
                row["speaker_id"], row["id"], row["text"], row["file"], row["audio"]):
            sid = int(sid)
            if sid not in wanted_speakers or not text or not text.strip():
                continue
            payload = audio["bytes"]
            info = sf.info(io.BytesIO(payload))
            duration = info.frames / info.samplerate
            if not (MIN_SECONDS <= duration <= CAL_MAX_SECONDS):
                continue
            by_speaker[sid].append({
                "speaker_id": sid,
                "gender": speaker_meta[sid]["gender"],
                "speaker_name": speaker_meta[sid]["name"],
                "utterance_id": str(uid),
                "transcript": " ".join(text.split()),
                "source_path": file_path or audio.get("path") or "",
                "duration_sec": round(duration, 6),
                "sample_rate": info.samplerate,
                "channels": info.channels,
                "source_encoding": info.format,
            })
    return by_speaker


def choose(candidates: list[dict], split: str, n: int, excluded: set[str],
           max_seconds: float = MAX_SECONDS) -> list[dict]:
    rows = [c for c in candidates
            if c["utterance_id"] not in excluded and c["duration_sec"] <= max_seconds]
    rows.sort(key=lambda c: selection_key(split, c["utterance_id"]))
    return rows[:n]


def decode_selected(parquet: Path, wanted: set[str]) -> dict[str, tuple[np.ndarray, int, dict]]:
    """Second pass: decode only the selected utterances."""
    found = {}
    for batch in pq.ParquetFile(parquet).iter_batches(
            batch_size=256, columns=["speaker_id", "id", "audio"]):
        row = batch.to_pydict()
        for sid, uid, audio in zip(row["speaker_id"], row["id"], row["audio"]):
            uid = str(uid)
            if uid not in wanted or uid in found:
                continue
            wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            found[uid] = (np.ascontiguousarray(wav, dtype=np.float32), int(sr), audio)
    missing = wanted - set(found)
    if missing:
        raise RuntimeError(f"selected utterances missing in parquet: {sorted(missing)[:5]}")
    return found


def write_split(name: str, rows: list[dict], decoded: dict, out_dir: Path) -> list[dict]:
    folder = out_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for row in rows:
        wav, sr, _ = decoded[row["utterance_id"]]
        path = folder / f"{row['utterance_id']}.wav"
        sf.write(path, wav, sr, subtype="FLOAT")
        info = sf.info(path)
        written.append({
            **row,
            "id": f"{name}:{row['utterance_id']}",
            "wav_path": str(path),
            "wav_relative_path": str(path.relative_to(out_dir)),
            "wav_sha256": sha256_file(path),
            "wav_duration_sec": round(info.frames / info.samplerate, 6),
            "wav_sample_rate": info.samplerate,
            "wav_subtype": info.subtype,
        })
    return written


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    ap.add_argument("--speakers", type=Path, default=DEFAULT_SPEAKERS)
    ap.add_argument("--a095-manifest", type=Path, default=DEFAULT_A095_MANIFEST)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    manifest_path = args.out_dir / "manifest.json"
    if manifest_path.exists() and not args.force:
        print(f"manifest exists: {manifest_path} (use --force to rebuild)")
        return 0

    meta = parse_speakers(args.speakers)
    excl = a095_exclusions(args.a095_manifest)
    parquet_present = {int(v) for v in pq.read_table(
        args.parquet, columns=["speaker_id"]).column("speaker_id").to_pylist()}
    dev = {sid for sid, m in meta.items()
           if m["subset"] == "dev-clean" and sid in parquet_present}
    eval_speakers = excl["eval_speakers"]
    test_speakers = sorted(dev - eval_speakers)
    if len(test_speakers) != 10:
        raise RuntimeError(f"expected 10 non-A095-eval dev-clean speakers, got {len(test_speakers)}")
    if test_speakers != sorted(excl["target_speakers"]):
        raise RuntimeError("remaining speakers are not exactly A095's target pool: "
                           f"{sorted(excl['target_speakers'])} vs {test_speakers}")

    print(f"parquet speakers: {len(parquet_present)}; dev-clean: {len(dev)}; "
          f"A095 eval: {len(eval_speakers)}; test: {len(test_speakers)}")
    candidates = scan_metadata(args.parquet, set(test_speakers) | eval_speakers, meta)

    test_rows, test_neg_rows, cal_rows = [], [], []
    per_speaker = {}
    for sid in test_speakers:
        cand = candidates[sid]
        excluded = excl["eval_utterances"] | excl["target_utterances"]
        chosen = choose(cand, "test", TEST_PER_SPEAKER, excluded)
        if len(chosen) < TEST_PER_SPEAKER:
            raise RuntimeError(f"speaker {sid} has only {len(chosen)} test candidates")
        chosen_ids = {r["utterance_id"] for r in chosen}
        negs = choose(cand, "test_negative", TEST_NEG_PER_SPEAKER,
                      excluded | chosen_ids)
        if len(negs) < TEST_NEG_PER_SPEAKER:
            raise RuntimeError(f"speaker {sid} has only {len(negs)} test-negative candidates")
        test_rows.extend(chosen)
        test_neg_rows.extend(negs)
        per_speaker[sid] = {"gender": meta[sid]["gender"], "candidates": len(cand),
                            "test": len(chosen), "test_negative": len(negs)}
    for sid in sorted(eval_speakers):
        cand = candidates[sid]
        chosen = choose(cand, "calibration_negative", CAL_PER_SPEAKER,
                        excl["eval_utterances"] | excl["target_utterances"],
                        max_seconds=CAL_MAX_SECONDS)
        if len(chosen) < CAL_PER_SPEAKER:
            raise RuntimeError(f"speaker {sid} has only {len(chosen)} calibration candidates")
        cal_rows.extend(chosen)
        per_speaker[sid] = {"gender": meta[sid]["gender"], "candidates": len(cand),
                            "calibration_negative": len(chosen)}

    all_rows = test_rows + test_neg_rows + cal_rows
    decoded = decode_selected(args.parquet, {r["utterance_id"] for r in all_rows})
    written_test = write_split("test", test_rows, decoded, args.out_dir)
    written_neg = write_split("test_negative", test_neg_rows, decoded, args.out_dir)
    written_cal = write_split("calibration_negative", cal_rows, decoded, args.out_dir)

    smoke_ids = []
    for sid in [5694, 6313, 6241, 6319, 6295]:
        row = next(r for r in written_test if r["speaker_id"] == sid)
        smoke_ids.append(row["id"])

    manifest = {
        "schema": "a045.bench.manifest.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": "test",
        "selection_rule": (
            "Test/negative candidates: 6.0-12.0 s; calibration candidates: 6.0-15.0 s; "
            "non-empty transcript, not used by A095; candidates ordered by "
            "SHA256('a045-v1|<split>|<utterance_id>'); test = first 3 per test speaker; "
            "test negatives = next 10; calibration negatives = first 10 per A095 eval speaker."
        ),
        "caveats": [
            "All audio is LibriSpeech dev-clean, not the paper's test-clean + Common Voice.",
            "The 10 test speakers are A095's random-target pool, not A095 evaluation speakers.",
            "The 30 calibration speakers are A095 evaluation speakers; their exact A095 "
            "evaluation utterances are excluded from calibration.",
            "30 test positives are exploratory only; TPR@1%FPR cannot be claimed from them.",
        ],
        "source": {
            "parquet": str(args.parquet),
            "parquet_sha256": sha256_file(args.parquet),
            "speakers_txt": str(args.speakers),
            "speakers_txt_sha256": sha256_file(args.speakers),
            "a095_manifest": str(args.a095_manifest),
            **{k: (sorted(v) if isinstance(v, set) else v) for k, v in excl.items()},
        },
        "license": {
            "name": "CC BY 4.0",
            "corpus": "LibriSpeech dev-clean (OpenSLR SLR12)",
            "url": "https://www.openslr.org/12/",
        },
        "counts": {
            "test_positives": len(written_test),
            "test_speakers": len({r["speaker_id"] for r in written_test}),
            "test_negatives": len(written_neg),
            "calibration_negatives": len(written_cal),
            "calibration_speakers": len({r["speaker_id"] for r in written_cal}),
        },
        "smoke_ids": smoke_ids,
        "per_speaker": per_speaker,
        "samples": {
            "test": written_test,
            "test_negative": written_neg,
            "calibration_negative": written_cal,
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest["counts"], indent=2))
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())