"""Prepare bounded official LibriTTS splits alongside the stage-two manifest."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from contextlib import closing
import csv
from dataclasses import dataclass
from hashlib import sha256
from file_hash import file_digest
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import wave

from prepare_libritts import ArchiveDownload, EXCLUDED_STAGE1, LICENSE_URL, MAX_WAV_BYTES, pcm16_wav

SUBSETS = {
    "test-clean": ("test", "7bed3bdb047c4c197f1ad3bc412db59f"),
    "test-other": ("test", "ae3258249472a13b5abef2a816f733e4"),
    "train-clean-100": ("train", "4a8c202b78fe1bc0c47916a96a2767b2d"),
}
FIELDS = ("path", "speaker_id", "split", "official_subset", "utterance_id", "chapter_id",
          "duration_s", "samples", "sample_rate", "archive_member", "source_sha256",
          "wav_sha256", "pcm_sha256", "archive_url")


@dataclass(frozen=True)
class Clip:
    row: dict
    wav_bytes: bytes


def content_digest(raw):
    with wave.open(BytesIO(raw), "rb") as stream:
        return sha256(stream.readframes(stream.getnframes())).hexdigest(), stream.getnframes()


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def known_samples(manifests):
    speakers = set(EXCLUDED_STAGE1)
    hashes = set()
    for manifest in manifests:
        for row in read_manifest(manifest):
            speakers.add(row["speaker_id"])
            audio = manifest.parent / row["path"]
            if audio.is_file():
                hashes.add(content_digest(audio.read_bytes())[0])
            elif row.get("official_subset") and row.get("pcm_sha256"):
                hashes.add(row["pcm_sha256"])
            else:
                raise FileNotFoundError(f"无法核对既有语料：{audio}")
    return speakers, hashes


def write_manifest(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def round_robin(groups):
    queues = deque(deque(group) for group in groups.values())
    while queues:
        queue = queues.popleft()
        yield queue.popleft()
        if queue:
            queues.append(queue)


def take_duration(clips, seconds):
    total = 0.0
    for clip in clips:
        yield clip
        total += float(clip.row["duration_s"])
        if total >= seconds:
            return


def prepare(args):
    subset = args.subset
    training = subset == "train-clean-100"
    split, official_md5 = SUBSETS[subset]
    url = args.url or f"https://www.openslr.org/resources/60/{subset}.tar.gz"
    stream = args.archive.open("rb") if args.archive else ArchiveDownload(url, args.max_download_mib * 1024**2)
    speakers_to_skip, known = known_samples(args.exclude_manifest)
    clips = defaultdict(list)
    seconds_by_speaker = Counter()
    total = 0.0
    errors = []
    archived = set()
    completed = set()
    stream_error = None
    if args.verify_full_archive:
        if args.archive is None:
            raise ValueError("--verify-full-archive 仅支持完整本地归档。")
        with args.archive.open("rb") as existing:
            checked_md5 = file_digest(existing, "md5").hexdigest()
        if checked_md5 != official_md5:
            raise ValueError("本地完整归档 MD5 与 OpenSLR 不一致。")
    else:
        checked_md5 = None

    with closing(stream):
        try:
            with tarfile.open(fileobj=stream, mode="r|gz", bufsize=128 * 1024) as archive:
                for member in archive:
                    parts = PurePosixPath(member.name).parts
                    if len(parts) != 5 or parts[:2] != ("LibriTTS", subset) or not member.isfile():
                        continue
                    _, _, speaker, chapter, name = parts
                    if (not speaker.isdigit() or not chapter.isdigit()
                            or not re.fullmatch(rf"{speaker}_{chapter}_\d+_\d+\.wav", name)
                            or speaker in speakers_to_skip or name in archived
                            or speaker in completed):
                        continue
                    archived.add(name)
                    try:
                        if not 0 < member.size <= MAX_WAV_BYTES:
                            raise ValueError("WAV archive member size exceeds limit.")
                        with archive.extractfile(member) as audio:
                            raw = audio.read()
                        wav, duration = pcm16_wav(raw)
                        if not args.min_seconds <= duration <= args.max_seconds:
                            continue
                        pcm_hash, count = content_digest(wav)
                    except (ValueError, wave.Error, EOFError, OSError, subprocess.SubprocessError) as exc:
                        errors.append({"member": member.name, "error": f"{type(exc).__name__}: {exc}"})
                        continue
                    if pcm_hash in known:
                        continue
                    known.add(pcm_hash)
                    path = f"clips/{speaker}/{name}"
                    row = {
                        "path": path, "speaker_id": speaker, "split": split, "official_subset": subset,
                        "utterance_id": Path(name).stem, "chapter_id": chapter, "duration_s": round(duration, 6),
                        "samples": count, "sample_rate": 24_000, "archive_member": member.name,
                        "source_sha256": sha256(raw).hexdigest(), "wav_sha256": sha256(wav).hexdigest(),
                        "pcm_sha256": pcm_hash, "archive_url": url,
                    }
                    clips[speaker].append(Clip(row, wav))
                    total += duration
                    seconds_by_speaker[speaker] += duration
                    if training:
                        if seconds_by_speaker[speaker] >= args.max_minutes_per_speaker * 60:
                            completed.add(speaker)
                        if total >= args.minutes * 60:
                            break
                    elif len(clips[speaker]) >= args.clips_per_speaker:
                        completed.add(speaker)
                        if len(completed) >= args.speakers:
                            break
        except (tarfile.TarError, OSError, EOFError) as exc:
            stream_error = f"{type(exc).__name__}: {exc}"

    if not training and len(completed) >= args.speakers:
        clips = {speaker: group for speaker, group in clips.items() if speaker in completed}
    selected = list(round_robin(clips)) if training else [
        clip for group in clips.values() for clip in group
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    for clip in selected:
        destination = args.output / clip.row["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(clip.wav_bytes)
    write_manifest(args.output / "manifest.csv", [clip.row for clip in selected])

    tiers = {}
    if training:
        for minutes in (10, 30, 60):
            if minutes > args.minutes:
                continue
            tier = list(take_duration(selected, minutes * 60))
            seconds = sum(float(clip.row["duration_s"]) for clip in tier)
            manifest = f"manifest_{minutes}min.csv"
            write_manifest(args.output / manifest, [clip.row for clip in tier])
            tiers[manifest] = {
                "seconds": round(seconds, 3), "clips": len(tier),
                "speakers": len({clip.row["speaker_id"] for clip in tier}),
                "target_reached": seconds >= minutes * 60 - 1e-3,
            }
    provenance = {
        "source": url, "official_subset": subset, "project_split": split,
        "license": LICENSE_URL, "openslr_full_archive_md5": official_md5,
        "verified_full_archive_md5": checked_md5, "archive_name": args.archive.name if args.archive else None,
        "read_bytes": args.archive.stat().st_size if args.archive else stream.bytes_read,
        "archive_etag": None if args.archive else stream.etag,
        "archive_total_bytes": None if args.archive else stream.total,
        "clips": len(selected), "speakers": len({clip.row["speaker_id"] for clip in selected}),
        "seconds": round(sum(float(clip.row["duration_s"]) for clip in selected), 3),
        "request": {"speakers": args.speakers, "clips_per_speaker": args.clips_per_speaker,
                    "minutes": args.minutes, "max_minutes_per_speaker": args.max_minutes_per_speaker,
                    "min_seconds": args.min_seconds, "max_seconds": args.max_seconds,
                    "excluded_speakers": sorted(speakers_to_skip)},
        "preprocess_errors": errors, "archive_stream_error": stream_error, "training_tiers": tiers,
    }
    (args.output / "dataset.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    print(json.dumps(provenance, ensure_ascii=False, indent=2))
    reached = (provenance["seconds"] >= args.minutes * 60) if training else len(completed) >= args.speakers
    return int(not reached)


def audit(manifests):
    speakers, digests, utterances = defaultdict(set), defaultdict(list), defaultdict(list)
    counts = Counter()
    for manifest in manifests:
        for row in read_manifest(manifest):
            subset = row.get("official_subset") or "dev-clean"
            label = f'{subset}/{row["split"]}'
            counts[label] += 1
            speakers[row["speaker_id"]].add(label)
            path = manifest.parent / row["path"]
            raw = path.read_bytes()
            wav_sha = row.get("wav_sha256") or row.get("pcm_sha256")
            if wav_sha and sha256(raw).hexdigest() != wav_sha:
                raise ValueError(f"WAV hash mismatch: {path}")
            digest, _ = content_digest(raw)
            if row.get("official_subset") and digest != row["pcm_sha256"]:
                raise ValueError(f"PCM hash mismatch: {path}")
            digests[digest].append(str(path))
            utterances[row["utterance_id"]].append(str(path))
    return {
        "clips_by_split": dict(counts),
        "speakers_by_split": {label: sum(label in labels for labels in speakers.values()) for label in counts},
        "speaker_overlaps": {speaker: sorted(labels) for speaker, labels in speakers.items() if len(labels) > 1},
        "duplicate_pcm": [paths for paths in digests.values() if len(paths) > 1],
        "duplicate_utterance_ids": [paths for paths in utterances.values() if len(paths) > 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparser = parser.add_subparsers(dest="command", required=True)
    download = subparser.add_parser("prepare")
    download.add_argument("--subset", choices=SUBSETS, required=True)
    download.add_argument("--output", type=Path, required=True)
    download.add_argument("--archive", type=Path)
    download.add_argument("--url")
    download.add_argument("--verify-full-archive", action="store_true")
    download.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    download.add_argument("--max-download-mib", type=int, default=768)
    download.add_argument("--speakers", type=int, default=10)
    download.add_argument("--clips-per-speaker", type=int, default=10)
    download.add_argument("--minutes", type=float, default=60)
    download.add_argument("--max-minutes-per-speaker", type=float, default=8)
    download.add_argument("--min-seconds", type=float, default=1)
    download.add_argument("--max-seconds", type=float, default=18)
    check = subparser.add_parser("audit")
    check.add_argument("manifests", type=Path, nargs="+")
    check.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        if not (0 < args.min_seconds <= args.max_seconds <= 90 and min(
            args.max_download_mib, args.speakers, args.clips_per_speaker,
            args.minutes, args.max_minutes_per_speaker,
        ) > 0):
            parser.error("Duration, download limit and quotas must be positive and consistent.")
        return prepare(args)
    report = audit(args.manifests)
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    print(output, end="")
    return int(any(report[key] for key in ("speaker_overlaps", "duplicate_pcm", "duplicate_utterance_ids")))


if __name__ == "__main__":
    raise SystemExit(main())
