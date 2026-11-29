"""Download ranges with resume, optionally reusing the prefix of an existing partial file."""

import argparse
import concurrent.futures
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path


def download(url, destination, workers, expected_sha256=None, prefix=None):
    if destination.is_file():
        return
    response = subprocess.check_output(
        ["curl", "-fLsS", "--connect-timeout", "12", "--max-time", "45",
         "--retry", "3", "-r", "0-0", "-D", "-", "-o", os.devnull, url], text=True,
    )
    matches = re.findall(r"(?im)^content-range:\s*bytes 0-0/(\d+)\s*$", response)
    if not matches:
        raise ValueError("Server did not confirm byte-range support")
    size = int(matches[-1])
    work = destination.with_name(destination.name + ".ranges")
    work.mkdir(parents=True, exist_ok=True)
    origin = Path(prefix).stat().st_size if prefix else 0
    start_file = work / "prefix"
    if prefix and not start_file.is_file():
        with Path(prefix).open("rb") as source, start_file.open("wb") as storage:
            remaining = origin
            while remaining:
                block = source.read(min(remaining, 1024 * 1024))
                if not block:
                    raise OSError("Incomplete input prefix")
                storage.write(block)
                remaining -= len(block)
    origin = start_file.stat().st_size if start_file.exists() else 0
    block_size = 16 * 1024 ** 2
    blocks = [(i, min(i + block_size, size) - 1) for i in range(origin, size, block_size)]

    def get_range(bounds):
        start, end = bounds
        part = work / f"{start:013d}-{end:013d}"
        length = end - start + 1
        for attempt in range(7):
            have = part.stat().st_size if part.exists() else 0
            if have == length:
                return part
            if have > length:
                part.unlink()
                have = 0
            new = part.with_suffix(".chunk")
            header = part.with_suffix(".headers")
            result = subprocess.run(
                ["curl", "-fLsS", "--connect-timeout", "15", "--max-time", "180",
                 "-r", f"{start + have}-{end}", "-D", str(header), "-o", str(new), url],
                capture_output=True,
            )
            response_headers = header.read_text(errors="replace") if header.exists() else ""
            correct_range = f"bytes {start + have}-{end}/{size}"
            received = new.stat().st_size if new.exists() else 0
            current_length = part.stat().st_size if part.exists() else 0
            if current_length == length:
                new.unlink(missing_ok=True)
                return part
            if current_length != have:
                new.unlink(missing_ok=True)
                continue
            if correct_range in response_headers.lower() and 0 < received <= length - have:
                with part.open("ab") as output, new.open("rb") as response_body:
                    if os.fstat(output.fileno()).st_size != have:
                        continue
                    shutil.copyfileobj(response_body, output)
                new.unlink()
                if have + received == length:
                    print(f"{destination.name} bytes {start}-{end} ready", flush=True)
                    return part
            elif new.exists():
                new.unlink()
            if result.returncode:
                print(f"{destination.name} range {start}-{end} retry {attempt + 1}", flush=True)
        raise OSError(f"Could not download {destination.name}, range {start}-{end}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        local_blocks = list(pool.map(get_range, blocks))
    inputs = ([start_file] if origin else []) + local_blocks
    merged = destination.with_suffix(destination.suffix + ".assembling")
    digest = hashlib.sha256()
    with merged.open("wb") as output:
        for path in inputs:
            with path.open("rb") as source:
                while block := source.read(4 * 1024 ** 2):
                    digest.update(block)
                    output.write(block)
    if merged.stat().st_size != size or (expected_sha256 and digest.hexdigest() != expected_sha256):
        raise ValueError(f"Integrity check failed for {destination.name}")
    merged.replace(destination)
    for part in [start_file, *local_blocks]:
        for item in (part, part.with_suffix(".chunk"), part.with_suffix(".headers")):
            item.unlink(missing_ok=True)
    if not any(work.iterdir()):
        work.rmdir()
    print(f"{destination.name} ready sha256={digest.hexdigest()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--sha256")
    parser.add_argument("--prefix", type=Path)
    args = parser.parse_args()
    download(args.url, args.destination, args.jobs, args.sha256, args.prefix)
