"""Import the exact model and source files listed in checksums.json."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
EXPECTED = json.loads((HERE / "checksums.json").read_text(encoding="utf-8"))
MAX_FILE_BYTES = 1_500_000_000
MODEL_PATHS = {
    "v17.pt": "checkpoints/v17_g10/latest.pt",
    "fusion.pt": "official/checkpoints/fusion/best.pt",
    "release-169.pt": "official/assets/release-169.pt",
}


def archive_paths(name):
    """Recognize both the course packages and the original archive layouts."""
    yield f"algorithms/models/{name}"
    if name.endswith(".py"):
        for prefix in ("AudioMarkNet_artifacts/", "experiments/downloads/", ""):
            yield f"{prefix}amn_code/{name}"
    else:
        yield MODEL_PATHS[name]


def extract_verified(archive, member, name, digest):
    if archive.getinfo(member).file_size > MAX_FILE_BYTES:
        raise ValueError(f"文件超出大小限制 {member}")

    # Build the destination from the trusted manifest, never from the ZIP path.
    target = HERE / "models" / name
    target.parent.mkdir(exist_ok=True, parents=True)
    temporary = target.with_suffix(target.suffix + ".part")
    checksum = hashlib.sha256()
    try:
        with archive.open(member) as source, temporary.open("wb") as output:
            while chunk := source.read(1024 * 1024):
                checksum.update(chunk)
                output.write(chunk)

        if checksum.hexdigest() != digest:
            raise ValueError(f"SHA-256 不匹配 {name}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def restore(path):
    with ZipFile(path) as archive:
        members = set(archive.namelist())
        count = 0
        for name, digest in EXPECTED.items():
            member = next((p for p in archive_paths(name) if p in members), None)
            if member is None:
                continue
            extract_verified(archive, member, name, digest)
            print("OK", name)
            count += 1

        if not count:
            raise ValueError("未找到本项目运行文件，请检查压缩包。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    for path in parser.parse_args().archives:
        restore(path)
