"""Sample the three public corpora without expanding their complete archives."""

import argparse
import io
import json
import random
import re
import shutil
import subprocess
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


VCTK_URL = "https://datashare.ed.ac.uk/server/api/core/bitstreams/535f4286-e54c-4038-838c-a02285e32cb2/content"
LJ_MIRROR = "https://hf-mirror.com/datasets/flexthink/ljspeech/resolve/7367bcc"


def download_bytes(url, first, last):
    for attempt in range(5):
        try:
            response = requests.get(url, headers={"Range": f"bytes={first}-{last}"}, timeout=(10, 30))
            response.raise_for_status()
            pattern = rf"^bytes {first}-{last}/[0-9]+$"
            if response.status_code != 206 or not re.fullmatch(pattern, response.headers.get("Content-Range", "")):
                raise OSError(f"Invalid HTTP range response: {response.status_code}")
            if len(response.content) != last - first + 1:
                raise OSError("Incomplete HTTP range")
            return response.content, int(response.headers["Content-Range"].rsplit("/", 1)[1])
        except (requests.RequestException, OSError):
            if attempt == 4:
                raise


class RemoteZip(io.RawIOBase):
    def __init__(self, url, size, pool):
        self.url = url
        self.size = size
        self.pool = pool
        self.position = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        if self.position < 0:
            raise OSError("Position before start of ZIP file")
        return self.position

    def read(self, size=-1):
        remaining = max(0, self.size - self.position)
        size = remaining if size < 0 else min(size, remaining)
        offset = self.position
        self.position += size
        block = 512 * 1024
        intervals = [(start, min(start + block, offset + size) - 1)
                     for start in range(offset, offset + size, block)]
        if len(intervals) <= 1:
            return b"" if not intervals else download_bytes(self.url, *intervals[0])[0]
        return b"".join(self.pool.map(lambda bounds: download_bytes(self.url, *bounds)[0], intervals))


def select(names, count, seed):
    names = sorted(names)
    if len(names) < count:
        raise ValueError(f"Found {len(names)} candidates, expected at least {count}")
    return sorted(random.Random(seed).sample(names, count))


def write_file(root, member, source):
    path = root / Path(member).name
    if not path.is_file():
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as output:
            shutil.copyfileobj(source, output)
        temporary.replace(path)
    return {"id": Path(member).stem, "path": str(path.resolve()), "member": member}


def extract_vctk(archive, target, count, seed, microphone, excluded=()):
    suffix = f"_{microphone}.flac"

    def candidates(source):
        members = {info.filename: info for info in source.infolist()
                   if "wav48_silence_trimmed/" in info.filename and info.filename.endswith(suffix)
                   and info.filename not in excluded}
        return members, select(members, count, seed)

    if archive.is_file():
        with zipfile.ZipFile(archive) as local:
            _, chosen = candidates(local)
            return [write_file(target, name, local.open(name)) for name in chosen]

    _, total_size = download_bytes(VCTK_URL, 0, 0)
    with ThreadPoolExecutor(max_workers=10) as pool:
        with zipfile.ZipFile(RemoteZip(VCTK_URL, total_size, pool)) as remote:
            members, chosen = candidates(remote)
            print(f"VCTK ZIP directory read. Fetching {len(chosen)} selected clips.", flush=True)

            def extract(name):
                info = members[name]
                if not (target / Path(name).name).exists():
                    local_zip = RemoteZip(VCTK_URL, total_size, pool)
                    with zipfile.ZipExtFile(
                        _vctk_compressed_file(local_zip, info), "r", info, close_fileobj=True,
                    ) as content:
                        return write_file(target, name, content)
                return write_file(target, name, io.BytesIO())

            return list(pool.map(extract, chosen))


def _vctk_compressed_file(reader, info):
    import struct

    reader.seek(info.header_offset)
    header = reader.read(30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError(f"Invalid ZIP local header for {info.filename}")
    name_size, extra_size = struct.unpack_from("<HH", header, 26)
    offset = info.header_offset + 30 + name_size + extra_size
    compressed, _ = download_bytes(reader.url, offset, offset + info.compress_size - 1)
    return io.BytesIO(compressed)


def extract_tar(archive, target, count, seed, suffix, containing):
    with tarfile.open(archive, "r|*") as source:
        names = [member.name for member in source
                 if member.isfile() and member.name.endswith(suffix) and containing in member.name]
    selected = set(select(names, count, seed))
    rows = []
    with tarfile.open(archive, "r|*") as source:
        for member in source:
            if member.name in selected:
                with source.extractfile(member) as content:
                    rows.append(write_file(target, member.name, content))
    return rows


def extract_lj_mirror(metadata, target, count, seed):
    import hashlib
    import wave

    metadata_bytes = metadata.read_bytes()
    expected = "852bce5c79e5184ba5bf2ea98aad4bcf49a5d787def5fd1f04fa2ab8aa6dc535"
    if hashlib.sha256(metadata_bytes).hexdigest() != expected:
        raise ValueError("LJSpeech index checksum mismatch")
    filenames = [f"{line.split('|', 1)[0]}.wav" for line in metadata_bytes.decode().splitlines()]
    if len(set(filenames)) != 13100:
        raise ValueError("LJSpeech index does not contain 13,100 unique items")

    def download(filename):
        path = target / filename
        if not path.is_file():
            partial = path.with_suffix(".part")
            subprocess.run(
                ["curl", "-fsSL", "--retry", "5", "--connect-timeout", "10", "--max-time", "75",
                 "-o", str(partial), f"{LJ_MIRROR}/wavs/{filename}?download=true"],
                check=True,
            )
            with wave.open(str(partial), "rb") as sample:
                if (sample.getframerate(), sample.getnchannels(), sample.getsampwidth()) != (22050, 1, 2):
                    raise ValueError(f"{filename} differs from the published LJSpeech PCM format")
                if len(sample.readframes(sample.getnframes())) != sample.getnframes() * 2:
                    raise ValueError(f"{filename} is truncated")
            partial.replace(path)
        return {"id": path.stem, "path": str(path.resolve()), "member": f"wavs/{filename}",
                "source": LJ_MIRROR}

    picked = select(filenames, count, seed)
    print(f"Fetching {len(picked)} LJSpeech WAVs from the pinned mirror.", flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        return list(pool.map(download, picked))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("protocol.json"))
    parser.add_argument("--corpus", choices=["VCTK", "LibriSpeech", "LJSpeech"], required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    seed, count = protocol["seed"], protocol["test_samples_per_corpus"]
    target = args.datasets / "eval" / args.corpus
    target.mkdir(parents=True, exist_ok=True)
    if args.corpus == "VCTK":
        data = extract_vctk(args.datasets / "VCTK-Corpus-0.92.zip", target, count, seed,
                            protocol["vctk_microphone"])
    elif args.corpus == "LibriSpeech":
        split = protocol["librispeech_split"]
        data = extract_tar(args.datasets / f"{split}.tar.gz", target, count, seed + 1, ".flac", f"{split}/")
    else:
        archive = args.datasets / "LJSpeech-1.1.tar.bz2"
        if archive.is_file():
            data = extract_tar(archive, target, count, seed + 2, ".wav", "/wavs/")
        else:
            data = extract_lj_mirror(args.datasets / "lj_index" / "metadata.csv", target, count, seed + 2)
    for item in data:
        item["corpus"] = args.corpus
        item["id"] = args.corpus + "/" + item["id"]
    manifest = target / "manifest.json"
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(sorted(data, key=lambda row: row["id"]), indent=2) + "\n")
    temporary.replace(manifest)
    print(f"{args.corpus}: {len(data)} clips at {manifest}", flush=True)


if __name__ == "__main__":
    main()
