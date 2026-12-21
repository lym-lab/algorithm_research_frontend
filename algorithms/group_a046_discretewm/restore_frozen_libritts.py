"""Restore exact frozen LibriTTS archive members and verify both WAV and PCM hashes."""
from __future__ import annotations

import argparse
import csv
import hashlib
from file_hash import file_digest
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
import tempfile
import wave

from prepare_libritts import ArchiveDownload, MAX_WAV_BYTES, pcm16_wav

PROJECT = Path(__file__).resolve().parents[2]
SUBSETS = ("test-clean", "test-other", "train-clean-100")
SOURCE = "https://www.openslr.org/resources/60/"


def sha_file(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def safe_relative(value):
    parts = PurePosixPath(value).parts
    if not parts or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", p) or p == ".." for p in parts):
        raise ValueError(f"不安全的相对路径：{value}")
    return parts


def plan(manifest, subset, speakers=(), limit=None):
    records = {}
    outputs = set()
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if speakers and row["speaker_id"] not in speakers:
                continue
            if limit is not None and len(records) >= limit:
                break
            member = "/".join(safe_relative(row["archive_member"]))
            rel = safe_relative(row["path"])
            expected = ("LibriTTS", subset, row["speaker_id"], row["chapter_id"],
                        row["utterance_id"] + ".wav")
            if (tuple(member.split("/")) != expected or rel != ("clips", row["speaker_id"], expected[-1])
                    or row["official_subset"] != subset or row["archive_url"] != f"{SOURCE}{subset}.tar.gz"
                    or row["sample_rate"] != "24000" or not 0 < int(row["samples"]) <= 90 * 24000
                    or not all(re.fullmatch(r"[0-9a-f]{64}", row[key])
                               for key in ("source_sha256","wav_sha256","pcm_sha256"))):
                raise ValueError(f"冻结清单来源、路径或格式不匹配：{member}")
            if member in records or rel in outputs:
                raise ValueError(f"冻结清单出现重复：{member}")
            outputs.add(rel)
            records[member] = row
    if not records:
        raise ValueError("没有可恢复的冻结记录。")
    return records


def check_wav(blob, row):
    if hashlib.sha256(blob).hexdigest() != row["wav_sha256"]:
        raise ValueError("WAV SHA-256 mismatch")
    with wave.open(BytesIO(blob), "rb") as wav:
        rate, count = wav.getframerate(), wav.getnframes()
        if (rate, count, wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (
                int(row["sample_rate"]), int(row["samples"]), 1, 2, "NONE"):
            raise ValueError("WAV metadata mismatch")
        pcm = wav.readframes(count)
    actual = hashlib.sha256(pcm).hexdigest()
    if len(pcm) != count * 2 or actual != row["pcm_sha256"]:
        raise ValueError("PCM SHA-256 or frame size mismatch")
    return {"sample_rate": rate, "samples": count, "pcm_sha256": actual}


def checked_archive(path, frozen):
    size = path.stat().st_size
    provenance = frozen["range_download"]
    if size == provenance["prefix_bytes"]:
        actual = sha_file(path)
        if actual != provenance["prefix_sha256"]:
            raise ValueError("冻结压缩前缀 SHA-256 不匹配。")
        return {"kind": "frozen_prefix", "bytes": size, "sha256": actual}
    if size == provenance["source_archive_bytes"]:
        with path.open("rb") as f:
            actual = file_digest(f, "md5").hexdigest()
        if actual != frozen["openslr_full_archive_md5"]:
            raise ValueError("官方完整归档 MD5 不匹配。")
        return {"kind": "full_archive", "bytes": size, "md5": actual}
    raise ValueError(f"归档大小异常：{size}。需要冻结前缀或官方完整归档。")


def download_prefix(path, frozen):
    info = frozen["range_download"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return checked_archive(path, frozen)
    reader = ArchiveDownload(frozen["source"], info["prefix_bytes"])
    part = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as out:
            part = Path(out.name)
            while reader.bytes_read < info["prefix_bytes"]:
                block = reader.read(1024 * 1024)
                if not block:
                    raise OSError("下载在达到冻结前缀长度之前结束。")
                out.write(block)
        record = checked_archive(part, frozen)
        os.replace(part, path)
        return {**record, "downloaded": True, "http_etag": reader.etag}
    finally:
        reader.close()
        if part is not None:
            part.unlink(missing_ok=True)


def atomic_write(target, blob):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(blob)
            out.close()
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)


def restore(records, archive, output, replace=False):
    pending = set(records)
    evidence = {}
    for name, row in records.items():
        target = output.joinpath(*safe_relative(row["path"]))
        if not target.resolve().is_relative_to(output.resolve()):
            raise ValueError(f"目标越界：{target}")
        if target.exists():
            try:
                result = check_wav(target.read_bytes(), row)
            except (OSError, ValueError, EOFError, wave.Error) as exc:
                if not replace:
                    evidence[name] = {"status": "existing_mismatch", "detail": str(exc)}
                    pending.remove(name)
            else:
                evidence[name] = {"status": "existing_verified", "archived_member_checked": False, **result}
                pending.remove(name)
    issue = None
    if pending:
        try:
            with tarfile.open(archive, "r|gz", bufsize=128 * 1024) as tar:
                for entry in tar:
                    name = entry.name.removeprefix("./")
                    if name not in pending:
                        continue
                    row = records[name]
                    try:
                        if not entry.isfile() or not 0 < entry.size <= MAX_WAV_BYTES:
                            raise ValueError("成员类型或大小异常。")
                        with tar.extractfile(entry) as data:
                            raw = data.read()
                        actual_source = hashlib.sha256(raw).hexdigest()
                        if actual_source != row["source_sha256"]:
                            raise ValueError("归档成员 SHA-256 不匹配。")
                        blob = raw if row["source_sha256"] == row["wav_sha256"] else pcm16_wav(raw)[0]
                        check_wav(blob, row)
                        target = output.joinpath(*safe_relative(row["path"]))
                        atomic_write(target, blob)
                        result = check_wav(target.read_bytes(), row)
                    except Exception as exc:
                        evidence[name] = {"status":"verification_failed", "detail":f"{type(exc).__name__}: {exc}"}
                    else:
                        evidence[name] = {"status":"restored", "archived_member_checked":True,
                                          "source_sha256":actual_source, **result}
                    pending.remove(name)
                    if not pending:
                        break
        except (OSError, tarfile.TarError, EOFError) as exc:
            issue = f"{type(exc).__name__}: {exc}"
    for name in pending:
        evidence[name] = {"status": "archive_member_missing", "detail":issue}
    return [{"archive_member": name, "path": row["path"], "speaker_id":row["speaker_id"], **evidence[name]}
            for name,row in records.items()], issue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", choices=SUBSETS, required=True)
    parser.add_argument("--tier", choices=("10","30","60"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--download-dir", type=Path, default=PROJECT / "data/.archive-cache")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--speaker", action="append", default=[])
    parser.add_argument("--replace-invalid", action="store_true")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or (args.tier and args.subset != "train-clean-100"):
        parser.error("正的 --limit；--tier 只适用于 train-clean-100。")
    frozen_dir = PROJECT / "data/stage3" / args.subset
    manifest = args.manifest or frozen_dir / (f"manifest_{args.tier}min.csv" if args.tier else "manifest.csv")
    archive = args.archive or args.download_dir / f"{args.subset}.frozen-prefix.tar.gz"
    report = {"subset":args.subset, "manifest":manifest.name, "source":f"{SOURCE}{args.subset}.tar.gz"}
    records = {}
    try:
        frozen = json.loads((frozen_dir / "dataset.json").read_text(encoding="utf-8"))
        records = plan(manifest, args.subset, args.speaker, args.limit)
        report["manifest_sha256"] = sha_file(manifest)
        report["archive"] = checked_archive(archive, frozen) if args.archive else download_prefix(archive, frozen)
        report["files"], report["archive_issue"] = restore(records, archive, args.output or frozen_dir, args.replace_invalid)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["files"] = [{"archive_member": name, "path": row["path"], "status":"archive_unavailable",
                            "detail":report["error"]} for name,row in records.items()]
    report["requested"] = len(records)
    report["ok"] = sum(x["status"] in ("restored", "existing_verified") for x in report["files"])
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"{args.subset}: {report['ok']}/{report['requested']}; {args.log}")
    if "error" in report:
        print(report["error"])
    return 0 if report["requested"] and report["ok"] == report["requested"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
