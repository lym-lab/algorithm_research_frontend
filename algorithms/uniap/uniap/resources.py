"""Download public release artifacts and official LibriSpeech archives explicitly.

Expected release sizes are from Mozilla's v0.9.3 release API. SHA256 values
are computed locally, not represented as upstream signatures/checksums.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

RESOURCES = {
    "checkpoint": ("https://github.com/mozilla/DeepSpeech/releases/download/v0.9.3/deepspeech-0.9.3-checkpoint.tar.gz", 645992216),
    "scorer": ("https://github.com/mozilla/DeepSpeech/releases/download/v0.9.3/deepspeech-0.9.3-models.scorer", 953363776),
    "pbmm": ("https://github.com/mozilla/DeepSpeech/releases/download/v0.9.3/deepspeech-0.9.3-models.pbmm", 188915987),
    "train-clean-100": ("https://www.openslr.org/resources/12/train-clean-100.tar.gz", None),
    "test-clean": ("https://www.openslr.org/resources/12/test-clean.tar.gz", None),
}


def download(url, destination, expected_size=None):
    destination = Path(destination)
    temporary = destination.with_name(destination.name + ".partial")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "UniAP-course-reproduction/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as handle:
            declared = response.headers.get("Content-Length")
            received = 0
            last_report = 0
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                handle.write(block)
                received += len(block)
                if received - last_report >= 64 * 1024 * 1024:
                    print(json.dumps({"file": destination.name, "MiB": received // 1024 // 1024}), flush=True)
                    last_report = received
        if declared and received != int(declared):
            raise RuntimeError("truncated HTTP response; partial file retained")
        if expected_size is not None and received != expected_size:
            raise RuntimeError("downloaded size differs from upstream release metadata")
        temporary.replace(destination)
    if expected_size is not None and destination.stat().st_size != expected_size:
        raise ValueError("existing file size mismatch: " + str(destination))
    digest = hashlib.sha256()
    with destination.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    metadata = {"url": url, "bytes": destination.stat().st_size, "sha256": digest.hexdigest(),
                "sha256_provenance": "computed locally; not an upstream authenticity signature"}
    destination.with_name(destination.name + ".download.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def extract(archive, directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(str(archive), "r:gz") as handle:
        members = handle.getmembers()
        for member in members:
            target = (directory / member.name).resolve()
            if not target.is_relative_to(directory) or not (member.isfile() or member.isdir()):
                raise ValueError("unsafe archive member: " + member.name)
        handle.extractall(str(directory), members=members)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", choices=list(RESOURCES), nargs="+")
    p.add_argument("--output", type=Path, default=Path("data/resources"))
    p.add_argument("--extract", action="store_true")
    args = p.parse_args()
    for name in args.names:
        url, size = RESOURCES[name]
        path = args.output / url.rsplit("/", 1)[-1]
        print(json.dumps(download(url, path, size)), flush=True)
        if args.extract and path.name.endswith(".tar.gz"):
            extract(path, args.output / ("checkpoint" if name == "checkpoint" else "speech"))


if __name__ == "__main__":
    main()
