"""Build and verify the complete stage-four archive and exact stage-three overlay."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

FROZEN_SHA = "a9f3a05b947e3458d0ed991edcff64126c4feef5c2c94ca26140ed756114aaa8"
CHANGES = "STAGE4_CHANGES.csv"
MANIFEST = "STAGE4_FILE_MANIFEST.csv"
CHANGED = {"PROJECT_STATUS.md", "algorithms/group_a046_discretewm/experiments/run.py"}


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def csv_bytes(headers, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def allowed(path):
    parts = path.parts
    return not (
        path.name in (CHANGES, MANIFEST)
        or {"__pycache__", ".git", ".archive-cache", "node_modules", ".venv"}.intersection(parts)
        or path.suffix in (".pyc", ".pem", ".key")
        or (parts[:2] == ("data", "stage3") and "clips" in parts)
    )


def content(archive):
    with zipfile.ZipFile(archive) as loaded:
        if loaded.testzip() is not None:
            raise ValueError(f"Corrupt ZIP: {archive}")
        result = {}
        for item in loaded.infolist():
            if item.is_dir():
                continue
            name = PurePosixPath(item.filename)
            if (name.is_absolute() or ".." in name.parts or "\\" in item.filename
                    or ":" in item.filename or item.filename in result):
                raise ValueError(f"Unportable or duplicate ZIP path: {item.filename}")
            result[item.filename] = loaded.read(item)
        return result


def archive(path, files):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as out:
        for name in sorted(files):
            item = zipfile.ZipInfo(name, (2026, 12, 18, 0, 0, 0))
            item.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            out.writestr(item, files[name], zipfile.ZIP_DEFLATED, compresslevel=6)
    path.with_suffix(".sha256").write_text(f"{digest(path.read_bytes())}  {path.name}\n")


def build(project, frozen, out):
    if digest(frozen.read_bytes()) != FROZEN_SHA:
        raise ValueError("Stage-three archive checksum does not match the approved freeze.")
    old = content(frozen)
    new = {}
    for file in project.rglob("*"):
        rel = file.relative_to(project)
        if file.is_file() and allowed(rel):
            if file.is_symlink():
                raise ValueError(f"Unexpected symlink: {file}")
            new[rel.as_posix()] = file.read_bytes()
    if set(old) - set(new):
        raise ValueError(f"Old files missing: {sorted(set(old) - set(new))}")
    actual_changes = {path for path in old if old[path] != new[path]}
    if actual_changes != CHANGED:
        raise ValueError(f"Changes to frozen paths require review: {sorted(actual_changes)}")
    changed = {}
    rows = []
    for path, blob in sorted(new.items()):
        original = old.get(path)
        if original != blob:
            changed[path] = blob
            rows.append((path, "added" if original is None else "modified",
                         "" if original is None else digest(original), digest(blob), len(blob)))
    new[CHANGES] = changed[CHANGES] = csv_bytes(
        ("path", "change", "stage3_sha256", "stage4_sha256", "stage4_bytes"), rows)
    new[MANIFEST] = changed[MANIFEST] = csv_bytes(
        ("path", "bytes", "sha256"),
        [(path, len(blob), digest(blob)) for path, blob in sorted(new.items())])
    out.mkdir(parents=True, exist_ok=True)
    full = out / "A046_DiscreteWM_stage4.zip"
    delta = out / "A046_DiscreteWM_stage4_delta.zip"
    archive(full, new)
    archive(delta, changed)
    published, overlay = content(full), content(delta)
    if published != new or (old | overlay) != published:
        raise ValueError("Full ZIP and stage-three-plus-delta are different.")
    (out / CHANGES).write_bytes(published[CHANGES])
    (out / MANIFEST).write_bytes(published[MANIFEST])
    print(json.dumps(dict(stage3_sha256=FROZEN_SHA, stage3_files=len(old),
                          full_files=len(published), delta_files=len(overlay),
                          replaced=sorted(actual_changes), unchanged_stage3_files=len(old)-len(actual_changes),
                          added_project_files=len(rows)-len(actual_changes), generated_manifests=2,
                          overlay_byte_for_byte=True, zip_crc_verified=True,
                          full_sha256=digest(full.read_bytes()), delta_sha256=digest(delta.read_bytes())), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--stage3", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.project.resolve(), args.stage3.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
