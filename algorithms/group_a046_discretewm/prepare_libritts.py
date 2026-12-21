"""Prepare a small, speaker-disjoint subset from the official LibriTTS archive."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import csv
from hashlib import sha256
from http.client import HTTPException
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from random import Random
import re
import subprocess
import tarfile
import time
from urllib.request import Request, urlopen
import wave

from watermark.baseline import SAMPLE_RATE

SOURCE_URL = "https://www.openslr.org/resources/60/dev-clean.tar.gz"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
EXCLUDED_STAGE1 = {"198", "3436", "5703"}
BLOCK_SIZE = 32 * 1024 * 1024
MAX_WAV_BYTES = 32 * 1024 * 1024
FIELDS = (
    "path", "speaker_id", "split", "utterance_id", "chapter_id", "duration_s",
    "archive_member", "source_sha256", "pcm_sha256",
)


class ArchiveDownload:
    """Read a bounded prefix using HTTP byte ranges where available."""

    def __init__(self, url, max_bytes):
        self.url = url
        self.limit = max_bytes
        self.bytes_read = 0
        self.total = None
        self.response = None
        self.response_end = 0
        self.etag = None

    def _open(self):
        if self.response is not None:
            self.response.close()
        start = self.bytes_read
        end = min(start + BLOCK_SIZE, self.limit) - 1
        headers = {"Range": f"bytes={start}-{end}", "User-Agent": "A046-LibriTTS-subset/1.0"}
        if self.etag and not self.etag.startswith("W/"):
            headers["If-Range"] = self.etag
        self.response = urlopen(Request(self.url, headers=headers), timeout=45)
        etag = self.response.headers.get("ETag")
        if self.etag and etag != self.etag:
            raise OSError("下载期间归档版本发生变化。")
        self.etag = etag
        if self.response.status == 200 and start == 0:
            length = self.response.headers.get("Content-Length")
            self.total = int(length) if length is not None else None
            self.response_end = min(self.total or self.limit, self.limit)
            return
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", self.response.headers.get("Content-Range", ""))
        if self.response.status != 206 or match is None:
            raise OSError("服务器响应不支持继续读取归档。")
        left, right, total = map(int, match.groups())
        if (left != start or right != min(end, total - 1)
                or (self.total is not None and self.total != total)):
            raise OSError("服务器返回的归档范围与请求不一致。")
        self.total, self.response_end = total, right + 1

    def read(self, size):
        if size <= 0 or (self.total is not None and self.bytes_read >= self.total):
            return b""
        if self.bytes_read >= self.limit:
            raise OSError("已达到下载上限，可提高 --max-download-mib 后重试。")
        for attempt in range(3):
            try:
                if self.bytes_read == self.response_end:
                    self._open()
                wanted = min(size, self.response_end - self.bytes_read)
                data = self.response.read(wanted)
                if len(data) != wanted:
                    raise OSError("归档下载提前结束。")
            except (OSError, HTTPException) as exc:
                self.close()
                self.response_end = self.bytes_read
                if attempt == 2:
                    raise OSError(f"无法读取归档的字节 {self.bytes_read}：{exc}") from exc
                time.sleep(attempt + 1)
            else:
                self.bytes_read += len(data)
                return data

    def close(self):
        if self.response is not None:
            self.response.close()


def pcm16_wav(raw):
    """Reuse a valid PCM16 WAV as-is, otherwise convert using FFmpeg."""
    try:
        return raw, wave_duration(raw)
    except (ValueError, wave.Error, EOFError):
        converted = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-ac", "1",
             "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-f", "wav",
             "-rf64", "never", "pipe:1"],
            input=raw, capture_output=True, check=True,
        ).stdout
        # FFmpeg uses unknown RIFF/data sizes on non-seekable output. Repack the frames.
        with wave.open(BytesIO(converted), "rb") as source:
            frames = source.readframes(len(converted) // 2)
        output = BytesIO()
        with wave.open(output, "wb") as destination:
            destination.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            destination.writeframes(frames)
        data = output.getvalue()
        return data, wave_duration(data)


def wave_duration(data):
    with wave.open(BytesIO(data), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError("期望 24 kHz 单声道 PCM16 WAV。")
        count = source.getnframes()
        if not count or len(source.readframes(count)) != 2 * count:
            raise ValueError("WAV 采样点数与文件头不一致。")
        return count / SAMPLE_RATE


def speaker_splits(speakers, seed):
    ordered = sorted(speakers)
    if len(ordered) < 3:
        raise ValueError("至少需要 3 位不同说话人以隔离 train、val 和 test。")
    Random(seed).shuffle(ordered)
    held_out = max(1, round(len(ordered) * 0.2))
    labels = ["train"] * (len(ordered) - 2 * held_out) + ["val"] * held_out + ["test"] * held_out
    return dict(zip(ordered, labels))


def collect(stream, speakers, clips_per_speaker, min_seconds, max_seconds, excluded):
    selected = defaultdict(list)
    failures = []
    seen = set()
    finished = set()
    stream_error = None
    try:
        with tarfile.open(fileobj=stream, mode="r|gz", bufsize=128 * 1024) as archive:
            for member in archive:
                parts = PurePosixPath(member.name).parts
                if len(parts) != 5 or parts[:2] != ("LibriTTS", "dev-clean") or not member.isfile():
                    continue
                _, _, speaker, chapter, filename = parts
                if (speaker in excluded or speaker in finished or not speaker.isdigit()
                        or not chapter.isdigit()
                        or not re.fullmatch(rf"{speaker}_{chapter}_\d+_\d+\.wav", filename)
                        or filename in seen):
                    continue
                seen.add(filename)
                try:
                    if not 0 < member.size <= MAX_WAV_BYTES:
                        raise ValueError("WAV 归档成员大小异常。")
                    with archive.extractfile(member) as audio:
                        raw = audio.read()
                    data, duration = pcm16_wav(raw)
                except (ValueError, wave.Error, EOFError, OSError, subprocess.SubprocessError) as exc:
                    detail = exc.stderr.decode(errors="replace").strip() if isinstance(
                        exc, subprocess.CalledProcessError
                    ) and exc.stderr else str(exc)
                    failures.append({"archive_member": member.name, "error": f"{type(exc).__name__}: {detail}"})
                    continue
                if min_seconds <= duration <= max_seconds:
                    selected[speaker].append((member.name, chapter, filename, raw, data, duration))
                    if len(selected[speaker]) == clips_per_speaker:
                        finished.add(speaker)
                        if len(finished) == speakers:
                            break
    except (tarfile.TarError, EOFError, OSError) as exc:
        stream_error = f"{type(exc).__name__}: {exc}"
    return {speaker: selected[speaker] for speaker in sorted(finished)}, failures, stream_error


def prepare(
    output, *, archive=None, url=SOURCE_URL, speakers=10, clips_per_speaker=6,
    min_seconds=4.0, max_seconds=12.0, seed=46, max_download_mib=512,
):
    if speakers < 3 or clips_per_speaker < 1 or not 0 < min_seconds <= max_seconds <= 90:
        raise ValueError("需至少三位说话人，每位至少一段，且时长范围在 0 至 90 秒内。")
    if max_download_mib < 1:
        raise ValueError("max_download_mib 须为正数。")
    stream = Path(archive).open("rb") if archive else ArchiveDownload(url, max_download_mib * 1024**2)
    with closing(stream):
        selected, failures, error = collect(
            stream, speakers, clips_per_speaker, min_seconds, max_seconds, EXCLUDED_STAGE1,
        )
    if len(selected) < 3:
        raise ValueError(f"仅找到 {len(selected)} 位满足配额的说话人。{error or ''}")
    split_by_speaker = speaker_splits(selected, seed)
    output = Path(output)
    rows = []
    for speaker, clips in selected.items():
        for member, chapter, filename, raw, data, duration in clips:
            relative = Path("clips") / speaker / filename
            path = output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            rows.append({
                "path": relative.as_posix(), "speaker_id": speaker, "split": split_by_speaker[speaker],
                "utterance_id": Path(filename).stem, "chapter_id": chapter,
                "duration_s": round(duration, 6), "archive_member": member,
                "source_sha256": sha256(raw).hexdigest(), "pcm_sha256": sha256(data).hexdigest(),
            })
    with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "corpus": "LibriTTS dev-clean", "license": LICENSE_URL, "archive_url": url,
        "input_kind": "local_archive" if archive else "http_stream",
        "local_archive_name": Path(archive).name if archive else None,
        "download_bytes_read": None if archive else stream.bytes_read,
        "archive_total_bytes": None if archive else stream.total,
        "archive_etag": None if archive else stream.etag,
        "target_speakers": speakers, "clips_per_speaker": clips_per_speaker,
        "selected_speakers": len(split_by_speaker), "selected_clips": len(rows),
        "split_seed": seed, "speakers_by_split": {
            split: [key for key, value in split_by_speaker.items() if value == split]
            for split in ("train", "val", "test")
        },
        "min_seconds": min_seconds, "max_seconds": max_seconds,
        "excluded_stage1_speaker_ids": sorted(EXCLUDED_STAGE1), "stream_error": error,
        "preprocess_failures": failures,
    }
    (output / "dataset.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="使用已下载的 dev-clean.tar.gz")
    source.add_argument("--url", default=SOURCE_URL, help="官方归档 URL 或镜像 URL")
    parser.add_argument("--speakers", type=int, default=10)
    parser.add_argument("--clips-per-speaker", type=int, default=6)
    parser.add_argument("--min-seconds", type=float, default=4.0)
    parser.add_argument("--max-seconds", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=46)
    parser.add_argument("--max-download-mib", type=int, default=512)
    args = parser.parse_args()
    try:
        result = prepare(**vars(args))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return int(result["selected_speakers"] < args.speakers)


if __name__ == "__main__":
    raise SystemExit(main())
