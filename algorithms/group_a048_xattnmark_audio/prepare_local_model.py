"""Assemble the course service files from the published PaperFast 73k Release."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory


RELEASE_SHA256 = "5234a4520eaf442368cd84e06a44c69d4506da301bc179a1ec62e16d6fb3cdab"
METHOD_DIR = Path(__file__).resolve().parent
ROOT = METHOD_DIR.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Downloaded paper-fast-119-full-ema.tar.gz")
    parser.add_argument("--model-root", type=Path, default=ROOT / "models" / "paperfast-119")
    args = parser.parse_args()
    report = args.model_root / "report"
    if report.exists():
        parser.error(f"{report} already exists. Use the prepared model or choose another --model-root.")

    digest = hashlib.sha256()
    with args.archive.open("rb") as archive:
        for block in iter(lambda: archive.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != RELEASE_SHA256:
            parser.error("Archive SHA-256 differs from the published PaperFast Release.")
        archive.seek(0)
        args.model_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.model_root) as temporary:
            staging = Path(temporary)
            with tarfile.open(fileobj=archive, mode="r:gz") as release:
                for member in release:
                    relative = Path(member.name)
                    if not member.isfile() or not relative.parts or relative.parts[0] != "report" or ".." in relative.parts:
                        parser.error(f"Unexpected archive member: {member.name}")
                    target = staging / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with release.extractfile(member) as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)

            prepared = staging / "report"
            shutil.copy2(METHOD_DIR / "inference" / "metadata.json", prepared)
            shutil.copytree(METHOD_DIR / "results", prepared / "results")
            shutil.copytree(ROOT / "public" / "samples" / METHOD_DIR.name, prepared / "samples" / "xattnmark_audio")
            prepared.rename(report)
    print(report.resolve())


if __name__ == "__main__":
    main()
