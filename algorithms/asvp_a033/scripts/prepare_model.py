"""Prepare the official YourTTS release without using a system-wide cache."""
import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/coqui-ai/TTS/releases/download/v0.10.1_models/tts_models--multilingual--multi-dataset--your_tts.zip"


def prepare(archive, output):
    output.mkdir(parents=True, exist_ok=True)
    # Only release basenames are extracted; archive paths cannot escape output.
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if not item.is_dir():
                target = output / Path(item.filename).name
                if target.exists():
                    raise FileExistsError(f"Refusing to overwrite {target}")
                with z.open(item) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    for name in ["config.json", "model_file.pth", "config_se.json", "model_se.pth"]:
        if not (output / name).is_file():
            raise FileNotFoundError(output / name)
    fingerprint = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(output.iterdir()) if p.is_file()}
    (output / "release-sha256.json").write_text(json.dumps(fingerprint, indent=2) + "\n")
    print(json.dumps(fingerprint, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/downloads/your_tts.zip"))
    parser.add_argument("--output", type=Path, default=Path("models/your_tts"))
    args = parser.parse_args()
    if not args.archive.exists():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        part = args.archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(args.archive)
    prepare(args.archive, args.output)
