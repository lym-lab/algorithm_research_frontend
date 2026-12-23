"""Select LibriSpeech dev-clean utterances for the pilot and formal protocols.

Speaker gender comes from the official SPEAKERS.TXT. Selection is deterministic.

pilot (v1): 5 male + 5 female evaluation speakers, one 2-5 s utterance each, plus
one held-out AR reference per gender.

formal30 (v2): 15 male + 15 female evaluation speakers (30 distinct speakers),
one 5-10 s utterance each; the remaining five speakers per gender form a held-out
pool of 3-6 s utterances used as random AR targets. This follows the paper's
"screening subset + random-target pool" design at a scale that fits dev-clean.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from .paths import DATA_DIR, PARQUET_PATH, SPEAKERS_TXT

EVAL_SECONDS = (2.0, 5.0)
AR_SECONDS = (3.0, 6.0)
EVAL_TARGET_SEC = 3.5
AR_TARGET_SEC = 4.5
# Some dev-clean speakers (e.g. 1673) have only a few 2-5 s utterances spread
# beyond their first dozen files; 64 keeps selection deterministic and complete.
MAX_CANDIDATES_PER_SPEAKER = 64

FORMAL_EVAL_PER_GENDER = 15
FORMAL_EVAL_SECONDS = (5.0, 10.0)
FORMAL_EVAL_TARGET_SEC = 7.0
FORMAL_POOL_PER_GENDER = 5
FORMAL_POOL_SECONDS = (3.0, 6.0)
FORMAL_POOL_TARGET_SEC = 4.5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_speakers(path: Path) -> dict[str, dict]:
    speakers: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip() or line.lstrip().startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 5 or not parts[0].isdigit():
            continue
        sid, gender, subset, minutes, name = parts[:5]
        speakers[sid] = {
            "gender": gender,
            "subset": subset,
            "minutes": float(minutes),
            "name": name,
        }
    return speakers


def _decode_audio(audio_value) -> tuple[np.ndarray, int, str | None]:
    data = None
    original_path = None
    if isinstance(audio_value, dict):
        data = audio_value.get("bytes")
        original_path = audio_value.get("path")
    elif isinstance(audio_value, (bytes, bytearray, memoryview)):
        data = bytes(audio_value)
    if not data:
        raise ValueError("parquet audio row has no bytes")
    wave, sample_rate = sf.read(io.BytesIO(data), always_2d=False, dtype="float32")
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    return np.asarray(wave, dtype=np.float32), int(sample_rate), original_path


def _speaker_id_of(record: dict, file_path: str | None) -> str | None:
    sid = record.get("speaker_id")
    if sid is not None and str(sid).strip() not in ("", "None"):
        return str(int(sid)) if isinstance(sid, (int, np.integer)) else str(sid)
    if file_path:
        for part in reversed(file_path.replace("\\", "/").split("/")[:-1]):
            if part.isdigit():
                return str(int(part))
    return None


def _choose_speakers(speakers: dict[str, dict], present: set[str]):
    def ids(gender: str) -> list[str]:
        values = [
            sid for sid, meta in speakers.items()
            if meta["gender"] == gender and meta["subset"] == "dev-clean" and sid in present
        ]
        return sorted(values, key=int)

    male, female = ids("M"), ids("F")
    if len(male) < 6 or len(female) < 6:
        raise RuntimeError(
            f"need at least 6 dev-clean speakers per gender, found male={len(male)} female={len(female)}"
        )
    return male[:5], female[:5], male[5], female[5]


@dataclass
class Candidate:
    speaker_id: str
    gender: str
    transcript: str
    duration: float
    wav: np.ndarray
    sample_rate: int
    source_path: str
    utter_id: str

    def distance(self, target: float) -> float:
        return abs(self.duration - target)


def _parquet_columns(parquet: Path) -> list[str]:
    import pyarrow.parquet as pq
    names = pq.ParquetFile(parquet).schema_arrow.names
    columns = [c for c in ("file", "audio", "text", "speaker_id", "id") if c in names]
    if "audio" not in columns:
        raise RuntimeError(f"parquet has no audio column: {names}")
    return columns


def _present_speakers(parquet: Path, has_speaker_id: bool) -> set[str]:
    import pyarrow.parquet as pq
    column = "speaker_id" if has_speaker_id else "file"
    present = set()
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=1024, columns=[column]):
        for value in batch.column(0).to_pylist():
            if value is None:
                continue
            if isinstance(value, (int, np.integer)):
                present.add(str(int(value)))
            else:
                sid = _speaker_id_of({"speaker_id": None}, str(value))
                if sid:
                    present.add(sid)
    return present


def _candidates(parquet: Path, speaker_ids: set[str], metadata: dict[str, dict],
                columns: list[str]):
    import pyarrow.parquet as pq
    collected = {sid: 0 for sid in speaker_ids}
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=64, columns=columns):
        for record in batch.to_pylist():
            file_path = record.get("file")
            sid = _speaker_id_of(record, file_path)
            if sid not in speaker_ids or collected[sid] >= MAX_CANDIDATES_PER_SPEAKER:
                continue
            text = (record.get("text") or "").strip()
            if not text:
                continue
            try:
                wav, sample_rate, audio_path = _decode_audio(record.get("audio"))
            except Exception:
                continue
            transcript = " ".join(text.split())
            utter_id = str(record.get("id") or Path(file_path or audio_path or "").stem)
            collected[sid] += 1
            yield Candidate(
                speaker_id=sid,
                gender=metadata[sid]["gender"],
                transcript=transcript,
                duration=len(wav) / sample_rate,
                wav=wav,
                sample_rate=sample_rate,
                source_path=file_path or audio_path or "",
                utter_id=utter_id,
            )


def _best(sid: str, candidates: list[Candidate], seconds: tuple[float, float], target: float) -> Candidate:
    valid = [c for c in candidates if seconds[0] <= c.duration <= seconds[1]]
    if not valid:
        raise RuntimeError(f"no {seconds[0]}-{seconds[1]} s candidate for speaker {sid}")
    return min(valid, key=lambda c: (c.distance(target), c.utter_id))


def _write_wav(path: Path, candidate: Candidate, base_dir: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, candidate.wav, candidate.sample_rate, subtype="PCM_16")
    return {
        "path": str(path),
        "relative_path": str(path.relative_to(base_dir)),
        "sha256": sha256_file(path),
        "sample_rate": candidate.sample_rate,
        "duration_sec": round(len(candidate.wav) / candidate.sample_rate, 3),
    }


def _prepare_formal(parquet: Path, speakers_txt: Path, data_dir: Path,
                    force: bool) -> dict:
    data_dir = data_dir.resolve()
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists() and not force:
        print(f"manifest already exists: {manifest_path} (use --force to rebuild)")
        return json.loads(manifest_path.read_text())

    if not parquet.exists():
        raise FileNotFoundError(f"parquet not found: {parquet} (download dev-clean first)")
    if not speakers_txt.exists():
        raise FileNotFoundError(f"SPEAKERS.TXT not found: {speakers_txt}")

    metadata = parse_speakers(speakers_txt)
    columns = _parquet_columns(parquet)
    present = _present_speakers(parquet, "speaker_id" in columns)
    dev_ids = {
        gender: sorted(
            (sid for sid, meta in metadata.items()
             if meta["gender"] == gender and meta["subset"] == "dev-clean" and sid in present),
            key=int,
        )
        for gender in ("M", "F")
    }
    if any(len(dev_ids[g]) < FORMAL_EVAL_PER_GENDER + FORMAL_POOL_PER_GENDER for g in ("M", "F")):
        raise RuntimeError(f"formal protocol needs at least 20 dev-clean speakers per gender: {dev_ids}")

    # Decode candidates for all dev-clean speakers so unavailable durations can be
    # skipped deterministically instead of aborting the selection.
    all_ids = set(dev_ids["M"]) | set(dev_ids["F"])
    candidates: dict[str, list[Candidate]] = {sid: [] for sid in all_ids}
    for candidate in _candidates(parquet, all_ids, metadata, columns):
        candidates[candidate.speaker_id].append(candidate)

    eval_ids: list[str] = []
    pool_ids: list[str] = []
    for gender in ("M", "F"):
        usable = [
            sid for sid in dev_ids[gender]
            if any(FORMAL_EVAL_SECONDS[0] <= c.duration <= FORMAL_EVAL_SECONDS[1]
                   for c in candidates[sid])
        ]
        if len(usable) < FORMAL_EVAL_PER_GENDER:
            raise RuntimeError(
                f"only {len(usable)} {gender} speakers have a "
                f"{FORMAL_EVAL_SECONDS[0]}-{FORMAL_EVAL_SECONDS[1]} s utterance"
            )
        chosen = usable[:FORMAL_EVAL_PER_GENDER]
        remaining = [
            sid for sid in dev_ids[gender] if sid not in chosen
            and any(FORMAL_POOL_SECONDS[0] <= c.duration <= FORMAL_POOL_SECONDS[1]
                    for c in candidates[sid])
        ]
        if len(remaining) < FORMAL_POOL_PER_GENDER:
            raise RuntimeError(
                f"only {len(remaining)} held-out {gender} speakers have a "
                f"{FORMAL_POOL_SECONDS[0]}-{FORMAL_POOL_SECONDS[1]} s utterance"
            )
        eval_ids.extend(chosen)
        pool_ids.extend(remaining[:FORMAL_POOL_PER_GENDER])

    if len(set(eval_ids)) != 30:
        raise RuntimeError(f"formal evaluation set must contain 30 distinct speakers, got {len(set(eval_ids))}")
    if set(eval_ids) & set(pool_ids):
        raise RuntimeError("random-target pool overlaps the evaluation speakers")

    base_dir = data_dir.parent
    samples = []
    for sid in eval_ids:
        best = _best(sid, candidates[sid], FORMAL_EVAL_SECONDS, FORMAL_EVAL_TARGET_SEC)
        gender = metadata[sid]["gender"]
        sample_id = f"ls_{gender.lower()}{sid}"
        wav_info = _write_wav(data_dir / "librispeech_eval" / f"{sample_id}.wav", best, base_dir)
        samples.append({
            "id": sample_id,
            "speaker_id": sid,
            "speaker_name": metadata[sid]["name"],
            "gender": gender,
            "transcript": best.transcript,
            "source_path": best.source_path,
            "utterance_id": best.utter_id,
            "duration_sec": round(best.duration, 3),
            **wav_info,
        })

    target_pool = []
    for sid in pool_ids:
        best = _best(sid, candidates[sid], FORMAL_POOL_SECONDS, FORMAL_POOL_TARGET_SEC)
        gender = metadata[sid]["gender"]
        target_id = f"tgt_{gender.lower()}{sid}"
        wav_info = _write_wav(data_dir / "target_pool" / f"{target_id}.wav", best, base_dir)
        target_pool.append({
            "id": target_id,
            "speaker_id": sid,
            "speaker_name": metadata[sid]["name"],
            "gender": gender,
            "transcript": best.transcript,
            "source_path": best.source_path,
            "utterance_id": best.utter_id,
            "duration_sec": round(best.duration, 3),
            **wav_info,
        })

    manifest = {
        "schema": "a095.librispeech.manifest.v2",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "name": "formal30",
            "description": (
                "30 名不同 dev-clean 说话人（15 男 15 女），每人一条 5-10 秒完整句；"
                "另取每性别 5 名未参与评测的说话人，各一条 3-6 秒语音构成随机 AR 目标池。"
            ),
            "eval_per_gender": FORMAL_EVAL_PER_GENDER,
            "eval_seconds": list(FORMAL_EVAL_SECONDS),
            "eval_target_sec": FORMAL_EVAL_TARGET_SEC,
            "pool_per_gender": FORMAL_POOL_PER_GENDER,
            "pool_seconds": list(FORMAL_POOL_SECONDS),
            "pool_target_sec": FORMAL_POOL_TARGET_SEC,
            "target_policy": "seeded uniform random pool sample per source; same target reused across methods for that source",
        },
        "license": {
            "name": "CC BY 4.0",
            "corpus": "LibriSpeech dev-clean (OpenSLR SLR12)",
            "url": "https://www.openslr.org/12/",
            "note": "评测与随机 AR 目标音频均截自 LibriSpeech；转写文本随语料发布。",
        },
        "source": {
            "parquet": str(parquet),
            "parquet_sha256": sha256_file(parquet),
            "speakers_txt": str(speakers_txt),
            "speakers_txt_sha256": sha256_file(speakers_txt),
            "subset": "dev-clean",
        },
        "selection_rule": (
            "每性别按 speaker id 升序取前 15 名有 5-10 秒语音的说话人作为评测集，"
            "再从未入选说话人中按 id 升序取前 5 名有 3-6 秒语音者作为随机目标池。"
            "评测句从 5-10 秒候选中选最接近 7.0 秒者，目标池从 3-6 秒候选中选最接近 4.5 秒者；"
            "候选来自 parquet 顺序，按 utterance id 决平。"
        ),
        "speaker_counts": {
            "eval_male": sum(1 for s in samples if s["gender"] == "M"),
            "eval_female": sum(1 for s in samples if s["gender"] == "F"),
            "pool_male": sum(1 for t in target_pool if t["gender"] == "M"),
            "pool_female": sum(1 for t in target_pool if t["gender"] == "F"),
        },
        "samples": samples,
        "target_pool": target_pool,
    }
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    with (data_dir / "samples.csv").open("w", encoding="utf-8") as handle:
        handle.write("id,speaker_id,gender,duration_sec,transcript,path\n")
        for item in samples:
            transcript = item["transcript"].replace('"', '""')
            handle.write(
                f"{item['id']},{item['speaker_id']},{item['gender']},"
                f"{item['duration_sec']},\"{transcript}\",{item['relative_path']}\n"
            )
    with (data_dir / "targets.csv").open("w", encoding="utf-8") as handle:
        handle.write("id,speaker_id,gender,duration_sec,transcript,path\n")
        for item in target_pool:
            transcript = item["transcript"].replace('"', '""')
            handle.write(
                f"{item['id']},{item['speaker_id']},{item['gender']},"
                f"{item['duration_sec']},\"{transcript}\",{item['relative_path']}\n"
            )
    print(f"wrote {manifest_path}")
    for item in samples:
        print(f"  {item['id']:>10} {item['gender']} {item['duration_sec']:.2f}s {item['transcript'][:60]}")
    print(f"  target pool: {len(target_pool)} speakers "
          f"({manifest['speaker_counts']['pool_male']}M/{manifest['speaker_counts']['pool_female']}F)")
    return manifest


def prepare(parquet: Path = PARQUET_PATH, speakers_txt: Path = SPEAKERS_TXT,
            data_dir: Path = DATA_DIR, force: bool = False,
            protocol: str = "pilot") -> dict:
    if protocol == "formal30":
        return _prepare_formal(parquet, speakers_txt, data_dir, force)
    if protocol != "pilot":
        raise ValueError(f"unknown protocol: {protocol}")
    data_dir = data_dir.resolve()
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists() and not force:
        print(f"manifest already exists: {manifest_path} (use --force to rebuild)")
        return json.loads(manifest_path.read_text())

    if not parquet.exists():
        raise FileNotFoundError(f"parquet not found: {parquet} (download dev-clean first)")
    if not speakers_txt.exists():
        raise FileNotFoundError(f"SPEAKERS.TXT not found: {speakers_txt}")

    metadata = parse_speakers(speakers_txt)
    columns = _parquet_columns(parquet)
    present = _present_speakers(parquet, "speaker_id" in columns)
    eval_male, eval_female, ar_male, ar_female = _choose_speakers(metadata, present)
    eval_speakers = eval_male + eval_female
    selected = set(eval_speakers) | {ar_male, ar_female}

    candidates: dict[str, list[Candidate]] = {sid: [] for sid in selected}
    for candidate in _candidates(parquet, selected, metadata, columns):
        candidates[candidate.speaker_id].append(candidate)

    base_dir = data_dir.parent
    samples = []
    for sid in eval_speakers:
        best = _best(sid, candidates[sid], EVAL_SECONDS, EVAL_TARGET_SEC)
        gender = metadata[sid]["gender"]
        sample_id = f"ls_{gender.lower()}{sid}"
        wav_info = _write_wav(data_dir / "librispeech_eval" / f"{sample_id}.wav", best, base_dir)
        samples.append({
            "id": sample_id,
            "speaker_id": sid,
            "speaker_name": metadata[sid]["name"],
            "gender": gender,
            "transcript": best.transcript,
            "source_path": best.source_path,
            "utterance_id": best.utter_id,
            "duration_sec": round(best.duration, 3),
            **wav_info,
        })

    ar_refs = {}
    for sid, role in ((ar_male, "male"), (ar_female, "female")):
        best = _best(sid, candidates[sid], AR_SECONDS, AR_TARGET_SEC)
        wav_info = _write_wav(data_dir / "ar_refs" / f"ar_ref_{role}.wav", best, base_dir)
        ar_refs[role] = {
            "speaker_id": sid,
            "speaker_name": metadata[sid]["name"],
            "gender": metadata[sid]["gender"],
            "transcript": best.transcript,
            "source_path": best.source_path,
            "utterance_id": best.utter_id,
            "duration_sec": round(best.duration, 3),
            **wav_info,
        }

    if len(samples) != 10:
        raise RuntimeError(f"expected 10 evaluation samples, got {len(samples)}")

    manifest = {
        "schema": "a095.librispeech.manifest.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "license": {
            "name": "CC BY 4.0",
            "corpus": "LibriSpeech dev-clean (OpenSLR SLR12)",
            "url": "https://www.openslr.org/12/",
            "note": "评测与 AR 参考音频均截自 LibriSpeech；转写文本随语料发布。",
        },
        "source": {
            "parquet": str(parquet),
            "parquet_sha256": sha256_file(parquet),
            "speakers_txt": str(speakers_txt),
            "speakers_txt_sha256": sha256_file(speakers_txt),
            "subset": "dev-clean",
        },
        "selection_rule": (
            "每个性别取 dev-clean 中 speaker id 最小的 5 个说话人作为评测集；"
            "再取下一个（第 6 个）说话人作为 AR 参考，保证 AR 说话人不在评测集中。"
            "评测句从 2.0-5.0 秒候选中选最接近 3.5 秒者，AR 参考从 3.0-6.0 秒候选中选最接近 4.5 秒者；"
            "候选来自 parquet 顺序，按 utterance id 决平。"
        ),
        "ar_pairing": {
            "M": "female",
            "F": "male",
            "note": "男声评测样本使用女声 AR 参考，女声评测样本使用男声 AR 参考；同一 source 在所有方法中使用同一 AR 参考。",
        },
        "samples": samples,
        "ar_refs": ar_refs,
    }
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    csv_path = data_dir / "samples.csv"
    with csv_path.open("w", encoding="utf-8") as handle:
        handle.write("id,speaker_id,gender,duration_sec,transcript,path\n")
        for item in samples:
            transcript = item["transcript"].replace('"', '""')
            handle.write(
                f"{item['id']},{item['speaker_id']},{item['gender']},"
                f"{item['duration_sec']},\"{transcript}\",{item['relative_path']}\n"
            )
    print(f"wrote {manifest_path}")
    for item in samples:
        print(f"  {item['id']:>10} {item['gender']} {item['duration_sec']:.2f}s {item['transcript'][:60]}")
    print(f"  AR male  : speaker {ar_refs['male']['speaker_id']} {ar_refs['male']['duration_sec']:.2f}s")
    print(f"  AR female: speaker {ar_refs['female']['speaker_id']} {ar_refs['female']['duration_sec']:.2f}s")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the LibriSpeech evaluation manifest")
    parser.add_argument("--parquet", type=Path, default=PARQUET_PATH)
    parser.add_argument("--speakers", type=Path, default=SPEAKERS_TXT)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--protocol", default="pilot", choices=["pilot", "formal30"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare(args.parquet, args.speakers, args.data_dir, args.force, protocol=args.protocol)


if __name__ == "__main__":
    main()
