"""Shared constants, hashing, atomic JSON persistence, and archive helpers."""
import gzip
import hashlib
import json
import os
import tarfile
from pathlib import Path

ORDER = (
    "identity bandpass boost duck echo highpass lowpass mp3 "
    "pink_noise white_noise smooth speed resample aac encodec crop"
).split()
ARCH = ["full", "no_temporal", "no_crossattn"]
LABELS = {
    "no_crossattn": "w/o Cross-attn head",
    "full": "Full",
    "no_temporal": "w/o Modulation",
    "no_tf": "w/o TF loss",
    "no_gamma": "w/o Adaptive gamma",
}
ARMS = ("full", "no_tf", "no_gamma", "no_temporal", "no_crossattn")
QUALITY = ("full", "no_tf", "no_gamma")
MANIFEST = Path("SHA256SUMS")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def seal(folder, key, names):
    folder = Path(folder)
    write(folder / (key + ".done"), {name: digest(folder / name) for name in names})


def valid(folder, key):
    folder = Path(folder)
    try:
        files = json.loads((folder / (key + ".done")).read_text(encoding="utf-8"))
        return bool(files) and all(digest(folder / name) == h for name, h in files.items())
    except (ValueError, OSError, AttributeError):
        return False


def result(run, arm):
    run = Path(run)
    inputs = [run / arm / "checkpoint_last.pt", run / arm / "monitor_metrics.jsonl", MANIFEST]
    header = [digest(inputs[0]), digest(inputs[1])]
    key = hashlib.sha256("".join(header + [digest(MANIFEST)]).encode()).hexdigest()
    return run / "evaluation" / arm / key[:24]


def archive(run, tag, files):
    run = Path(run)
    dest = Path("returns")
    dest.mkdir(exist_ok=True)
    final = dest / (run.name + "-" + tag + ".tar.gz")
    tmp = final.with_suffix(".partial")
    with tarfile.open(tmp, "w:gz", compresslevel=3) as z:
        for src, name in files:
            z.add(src, "report/" + name, recursive=False)
        for p in (MANIFEST, Path("README.md"), Path("validation_index.json"), run / "preflight.json"):
            if not p.is_file():
                continue
            z.add(p, "report/protocol/" + p.name)
    with gzip.open(tmp) as f:
        while f.read(1 << 20):
            pass
    os.replace(tmp, final)
    print("RETURN_TAR", final, flush=True)
    return final


def archive_ok(run, arm, out):
    try:
        meta = json.loads((Path(out) / "archive.done").read_text(encoding="utf-8"))
        path = Path("returns") / (Path(run).name + "-" + arm + ".tar.gz")
        return meta["sha256"] == digest(path)
    except (OSError, ValueError, KeyError):
        return False
