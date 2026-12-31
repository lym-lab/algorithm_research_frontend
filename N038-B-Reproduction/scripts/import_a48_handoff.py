"""Copy a reviewed A48 archive into an isolated, content-addressed directory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    root = Path(__file__).resolve().parents[1] / "external" / f"a48_{digest[:12]}"
    if root.exists():
        raise FileExistsError(f"Handoff already exists: {root}")
    with zipfile.ZipFile(args.archive) as archive:
        members = archive.infolist()
        if sum(x.file_size for x in members) > 100_000_000:
            raise ValueError("Unexpectedly large handoff")
        names = set()
        for member in members:
            path = PurePosixPath(member.filename)
            if (path.is_absolute() or ".." in path.parts or ":" in member.filename
                    or "\\" in member.filename or member.filename in names
                    or (member.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError(f"Unsafe archive member: {member.filename}")
            names.add(member.filename)
        root.mkdir(parents=True)
        hashes = {}
        for member in members:
            target = root.joinpath(*PurePosixPath(member.filename).parts)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            content = archive.read(member)
            target.write_bytes(content)
            hashes[member.filename] = hashlib.sha256(content).hexdigest()
    receipt = {"archive": args.archive.name, "archive_sha256": digest,
               "directory": root.relative_to(root.parents[1]).as_posix(),
               "files": hashes}
    path = Path(__file__).resolve().parents[1] / "results" / "a48_import_receipt.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(root)


if __name__ == "__main__":
    main()
