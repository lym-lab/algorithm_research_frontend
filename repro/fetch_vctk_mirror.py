"""Complete the original Edinburgh ZIP using checked byte ranges from a pinned mirror."""

import argparse
import concurrent.futures
import hashlib
import os
import random
import struct
import threading
import time
from pathlib import Path

import requests


MIRROR = (
    "https://hf-mirror.com/datasets/duanyu027/vctk_0.92/resolve/"
    "f19d9dd818adf4759d1e81110a33fe9af926ccbb/DS_10283_3443.zip"
)
MIRROR_SIZE = 11749101088
ORIGINAL_SIZE = 11747302977
ORIGINAL_SHA256 = "f96258be9fdc2cbff6559541aae7ea4f59df3fcaf5cf963aae5ca647357e359c"
# The pinned DSpace export wraps the original ZIP in 32 KiB uncompressed DEFLATE blocks.
# The inner member's local header ends at byte 5346. Each stored block adds five bytes.
MEMBER_OFFSET = 5347
STORED_BLOCK = 32768
PART = 16 * 2**20
WINDOW = 4 * 2**20
connections = threading.local()


def original_window(start, length):
    first_block = start // STORED_BLOCK
    blocks = (length + STORED_BLOCK - 1) // STORED_BLOCK
    first = MEMBER_OFFSET + first_block * (STORED_BLOCK + 5)
    last = first + blocks * 5 + length - 1
    if not hasattr(connections, "session"):
        connections.session = requests.Session()
        connections.session.trust_env = False
    response = connections.session.get(
        MIRROR, headers={"Range": f"bytes={first}-{last}"}, timeout=(8, 22)
    )
    response.raise_for_status()
    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {first}-{last}/{MIRROR_SIZE}":
        raise ValueError("Mirror returned a different range")
    data = memoryview(response.content)
    if len(data) != last - first + 1:
        raise ValueError("Incomplete compressed range")
    original = bytearray()
    offset = 0
    for _ in range(blocks):
        final, size, complement = struct.unpack_from("<BHH", data, offset)
        expected = min(STORED_BLOCK, ORIGINAL_SIZE - start - len(original))
        if final not in (0, 1) or size != expected or size ^ complement != 65535:
            raise ValueError("Unexpected stored DEFLATE block")
        offset += 5
        original.extend(data[offset:offset + size])
        offset += size
    if len(original) != length or offset != len(data):
        raise ValueError("Decoded a different number of bytes")
    return original


def part_name(directory, start):
    end = min(start + PART, ORIGINAL_SIZE)
    return directory / f"{start:013d}-{end - 1:013d}"


def complete(path, size):
    try:
        return path.stat().st_size == size
    except FileNotFoundError:
        return False


def fetch_window(directory, start):
    origin = start // PART * PART
    part = part_name(directory, origin)
    length = min(WINDOW, ORIGINAL_SIZE - start)
    path = part.with_suffix(f".hf{(start - origin) // WINDOW}")
    for attempt in range(6):
        if complete(part, min(PART, ORIGINAL_SIZE - origin)) or complete(path, length):
            return
        try:
            payload = original_window(start, length)
            temporary = path.with_suffix(path.suffix + ".receiving")
            temporary.write_bytes(payload)
            os.replace(temporary, path)
            return
        except (OSError, ValueError, requests.RequestException):
            if attempt == 5:
                raise
            time.sleep(1 + attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    archive = args.archive
    if archive.is_file():
        return
    directory = archive.with_name(archive.name + ".ranges")
    directory.mkdir(parents=True, exist_ok=True)
    starts = list(range(0, ORIGINAL_SIZE, PART))
    remaining = [s for s in starts if not complete(part_name(directory, s), min(PART, ORIGINAL_SIZE - s))]
    random.Random(260611828).shuffle(remaining)
    windows = [n for s in remaining for n in range(s, min(s + PART, ORIGINAL_SIZE), WINDOW)]
    print(f"{len(starts) - len(remaining)} original parts already complete, {len(windows)} mirror windows remaining", flush=True)
    finished = 0
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        tasks = {pool.submit(fetch_window, directory, n): n for n in windows}
        for task in concurrent.futures.as_completed(tasks):
            task.result()
            n = tasks[task]
            origin = n // PART * PART
            part = part_name(directory, origin)
            size = min(PART, ORIGINAL_SIZE - origin)
            pieces = [(part.with_suffix(f".hf{i}"), min(WINDOW, size - pos))
                      for i, pos in enumerate(range(0, size, WINDOW))]
            if not complete(part, size) and all(complete(file, expected) for file, expected in pieces):
                temporary = part.with_suffix(".from-hf")
                with temporary.open("wb") as out:
                    for piece, _ in pieces:
                        out.write(piece.read_bytes())
                os.replace(temporary, part)
            if complete(part, size):
                for piece, _ in pieces:
                    piece.unlink(missing_ok=True)
            finished += 1
            if finished % 32 == 0 or finished == len(windows):
                print(f"Checked {finished}/{len(windows)} mirror windows", flush=True)
    if archive.is_file():
        return
    temp = archive.with_suffix(".verified-mirror.tmp")
    digest = hashlib.sha256()
    with temp.open("wb") as output:
        for start in starts:
            data = part_name(directory, start).read_bytes()
            if len(data) != min(PART, ORIGINAL_SIZE - start):
                raise ValueError(f"Missing original bytes at {start}")
            digest.update(data)
            output.write(data)
    if digest.hexdigest() != ORIGINAL_SHA256 or temp.stat().st_size != ORIGINAL_SIZE:
        raise ValueError("Edinburgh archive failed its official SHA-256 check")
    os.replace(temp, archive)
    print(f"Original VCTK archive verified, SHA-256 {digest.hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
