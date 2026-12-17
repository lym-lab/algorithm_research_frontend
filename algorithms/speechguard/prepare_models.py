"""Explicit model installation. Only copy the files used by the two inference models."""
import argparse
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from src.models import HUB, SPECS, checked, required, snapshot


def prepare(archive=None, download=False):
    for name, (revision, _, _, _) in SPECS.items():
        root = snapshot(name)
        if archive:
            with zipfile.ZipFile(archive) as z:
                root.mkdir(exist_ok=True, parents=True)
                for filename in required(name):
                    member = "hf-cache/hub/" + root.relative_to(HUB).as_posix() + "/" + filename
                    info = z.getinfo(member)
                    if info.file_size > 1500000000:
                        raise ValueError("Unexpected file size")
                    target = root/filename
                    if target.exists() and target.stat().st_size == info.file_size:
                        if filename != SPECS[name][1]:
                            if target.read_bytes() == z.read(info):
                                continue
                        else:
                            try:
                                checked(name)
                                continue
                            except (FileNotFoundError, ValueError):
                                pass
                    with tempfile.TemporaryDirectory(dir=root) as staging:
                        tmp = Path(staging)/filename
                        with z.open(info) as src, tmp.open("wb") as dest:
                            shutil.copyfileobj(src, dest, 1024*1024)
                        if filename == SPECS[name][1]:
                            from src.models import digest
                            if digest(tmp, tmp.stat().st_mtime_ns, info.file_size) != SPECS[name][2]:
                                raise ValueError("Weight checksum mismatch")
                        os.replace(tmp, target)
        elif download:
            from huggingface_hub import snapshot_download
            snapshot_download(name, revision=revision, cache_dir=str(HUB), allow_patterns=required(name))
        print("Verified", name, checked(name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path)
    source.add_argument("--download", action="store_true")
    args = parser.parse_args()
    prepare(args.archive, args.download)
