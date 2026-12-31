"""Validate the complete E20 local bundle and install outside the Git checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DEST = Path(os.environ.get("N038_MODEL_DIR", Path.home() / ".n038" / "e20"))


def install(path):
    table = json.loads((ROOT / "frozen20.json").read_bytes())
    validated = {}
    with ZipFile(path) as archive:
        for group, seeds in table["models"].items():
            for seed, row in seeds.items():
                name = f"weights/{group}/{seed}/e20.npz"
                if name != row["path"] or not (DEST / name).resolve().is_relative_to(DEST.resolve()):
                    raise ValueError("Unexpected path")
                if name not in archive.namelist():
                    name = "N038_E20_B_v2/project20_5bc7631f0d7f/" + name.split("/", 1)[1]
                if archive.getinfo(name).file_size > 1_000_000:
                    raise ValueError("Oversize model")
                data = archive.read(name)
                if hashlib.sha256(data).hexdigest() != row["sha256"]:
                    raise ValueError("Checkpoint mismatch " + name)
                target = DEST / row['path']
                if target.exists() and target.read_bytes() != data:
                    raise FileExistsError(f"Conflicting checkpoint at {target}")
                validated[target] = data
    if len(validated) != 40:
        raise ValueError("Expected 40 E20 checkpoints")
    for file, data in validated.items():
        file.parent.mkdir(parents=True, exist_ok=True)
        if not file.exists():
            with file.open("xb") as out:
                out.write(data)
    print("Verified 40 local E20 checkpoints in", DEST)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    install(ap.parse_args().archive)
