"""Relay checked ranges of the original VCTK ZIP to a resumable server download."""

import argparse
import concurrent.futures
import io
import json
import re
import sys
import time
from pathlib import Path, PurePosixPath

import paramiko
import requests


URLS = (
    "https://datashare.ed.ac.uk/server/api/core/bitstreams/535f4286-e54c-4038-838c-a02285e32cb2/content",
    "https://zenodo.org/api/records/10691876/files/VCTK-Corpus-0.92.zip/content",
)
TOTAL_SIZE = 11747302977
BLOCK_SIZE = 16 * 1024 ** 2


def ranges():
    return [(start, min(start + BLOCK_SIZE, TOTAL_SIZE) - 1)
            for start in reversed(range(0, TOTAL_SIZE, BLOCK_SIZE))]


def get_range(first, last):
    expected = f"bytes {first}-{last}/{TOTAL_SIZE}"
    for attempt in range(8):
        url = URLS[(attempt // 2) % len(URLS)]
        try:
            with requests.get(url, headers={"Range": f"bytes={first}-{last}"},
                              timeout=(12, 35), stream=True) as response:
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise OSError(f"Unexpected range response {response.status_code}")
                payload = io.BytesIO()
                for chunk in response.iter_content(256 * 1024):
                    payload.write(chunk)
                if payload.tell() != last - first + 1:
                    raise OSError("Incomplete range")
                payload.seek(0)
                return payload
        except (requests.RequestException, OSError):
            if attempt == 7:
                raise
            time.sleep(1 + attempt)


def transfer(host, port, user, folder, workers):
    auth = json.loads(sys.stdin.readline())
    ssh = paramiko.SSHClient()
    ssh.load_system_host_keys(str(Path.home() / ".ssh" / "known_hosts"))
    with ssh:
        ssh.connect(host, port=port, username=user, password=auth["password"], look_for_keys=False,
                    allow_agent=False, timeout=12, banner_timeout=15, auth_timeout=15)
        del auth
        ssh.get_transport().set_keepalive(20)
        scratch = PurePosixPath(folder)
        with ssh.open_sftp() as sftp:
            completed = {info.filename: info.st_size for info in sftp.listdir_attr(str(scratch))
                         if re.fullmatch(r"\d{13}-\d{13}", info.filename)}

        pending = [(first, last) for first, last in ranges()
                   if completed.get(f"{first:013d}-{last:013d}") != last - first + 1]
        print(f"{len(pending)} ranges missing; starting with the end of the archive", flush=True)

        def send(bounds):
            first, last = bounds
            destination = scratch / f"{first:013d}-{last:013d}"
            length = last - first + 1
            with ssh.open_sftp() as sftp:
                try:
                    if sftp.stat(str(destination)).st_size == length:
                        return 0
                except FileNotFoundError:
                    pass
                audio = get_range(first, last)
                partial = destination.with_suffix(".relay")
                sftp.putfo(audio, str(partial), file_size=length, confirm=True)
                sftp.posix_rename(str(partial), str(destination))
            return length

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(send, bounds): bounds for bounds in pending}
            total_bytes = 0
            failed = 0
            start = time.monotonic()
            for index, task in enumerate(concurrent.futures.as_completed(futures), 1):
                try:
                    total_bytes += task.result()
                except (requests.RequestException, OSError, paramiko.SSHException) as error:
                    failed += 1
                    print(f"Range {futures[task]} failed: {error}", flush=True)
                if index == 1 or index % 8 == 0 or index == len(futures):
                    elapsed = time.monotonic() - start
                    print(f"{index}/{len(futures)} checked, {total_bytes / 2**20:.0f} MiB relayed, "
                          f"{total_bytes / 2**20 / elapsed:.2f} MiB/s, {failed} failed", flush=True)
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    transfer(args.host, args.port, args.user, args.folder, args.jobs)
