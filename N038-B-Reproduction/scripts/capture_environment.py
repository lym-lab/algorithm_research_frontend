"""Capture software versions and source/config hashes for reviewable runs."""
from __future__ import annotations

import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import platform
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    packages = ["numpy", "scipy", "PyWavelets", "scikit-learn", "cryptography", "PyYAML",
                "psutil", "torch", "soundfile", "librosa", "imageio-ffmpeg", "pesq", "matplotlib"]
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    hashes = {}
    for directory, pattern in [("src", "*.py"), ("scripts", "*.py"), ("configs", "*.yaml")]:
        for path in sorted((root / directory).rglob(pattern)):
            hashes[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    paper = root.parent / "s11042-026-21865-8.pdf"
    result = {"python": sys.version, "platform": platform.platform(), "packages": versions,
              "file_sha256": hashes, "paper_sha256": hashlib.sha256(paper.read_bytes()).hexdigest()}
    receipt = root / "results/a48_import_receipt.json"
    if receipt.is_file():
        imported = json.loads(receipt.read_text(encoding="utf-8"))
        result["A48_handoff"] = {"archive_sha256": imported["archive_sha256"],
                                  "directory": imported["directory"], "file_sha256": imported["files"]}
    destination = root / "results/a48_exact/environment_verified.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    main()
