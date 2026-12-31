"""Build the E20 local training ZIP from the prepared project. Test audio is never opened."""
import argparse
import hashlib
import io
import json
import re
import wave
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

DEST = Path(__file__).resolve().parents[1] / "data"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(project):
    source = project.resolve() / "data"
    metadata = source / "metadata"

    def read(name):
        return json.loads((metadata / name).read_text(encoding="utf-8-sig"))

    records = read("partitions_v1.json")["records"]
    manifest = {r["sample_id"]: r for r in read("prepared_audio_manifest.json")["files"]}
    selected = [r for r in records if r["split"] in ("train", "validation")]
    if (sum(r["split"] == "train" for r in selected) != 29 or len(selected) != 35
            or len({r["sample_id"] for r in selected}) != 35):
        raise ValueError("Expected 29 train and 6 validation IDs with no overlap")
    if (DEST / "metadata").exists() or (DEST / "N038_audio20.zip").exists():
        raise FileExistsError("Local training data already exist. Use a clean project copy.")
    DEST.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=DEST) as tmp:
        base = Path(tmp)
        archive = base / "N038_audio20.zip"
        checks, splits, files = {}, [], []
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for row in selected:
                sid, split = row["sample_id"], row["split"]
                rec = manifest[sid]
                path = (project / rec["audio_path"]).resolve()
                if not re.fullmatch(r"[\w.-]+", sid) or not path.is_relative_to(source):
                    raise ValueError(f"Invalid ID or path for {sid}")
                data = path.read_bytes()
                if digest(data) != rec["prepared_sha256"]:
                    raise ValueError(f"Prepared file mismatch for {sid}")
                with wave.open(io.BytesIO(data), "rb") as w:
                    if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
                        raise ValueError(f"Wrong format for {sid}")
                    if split == "train":
                        w.setpos(60 * 16000)
                        pcm = w.readframes(64000)
                        if len(pcm) != 128000:
                            raise ValueError(f"Short training recording {sid}")
                        buf = io.BytesIO()
                        with wave.open(buf, "wb") as out:
                            out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                            out.writeframes(pcm)
                        data = buf.getvalue()
                    elif w.getnframes() < 2144000:
                        raise ValueError(f"Short validation recording {sid}")
                name = f"{split}/{sid}.wav"
                z.writestr(name, data)
                checks[name] = digest(data)
                splits.append(dict(sample_id=sid, split=split))
                files.append(dict(sample_id=sid, prepared_sha256=rec["prepared_sha256"]))
            z.writestr("checks.json", json.dumps(checks, indent=2))
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise IOError("ZIP verification failed")
        meta = base / "metadata"
        meta.mkdir()
        (meta / "partitions_v1.json").write_text(json.dumps(dict(records=splits)), encoding="utf8")
        (meta / "prepared_audio_manifest.json").write_text(json.dumps(dict(files=files)), encoding="utf8")
        meta.rename(DEST / "metadata")
        archive.rename(DEST / archive.name)
    print("OK 29 train clips and 6 validation recordings:", DEST / archive.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Old project containing data/metadata and prepared WAVs")
    prepare(parser.parse_args().project.resolve())
