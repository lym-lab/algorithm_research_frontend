"""Build one self-contained listening page per participant, using lossless audio."""

import argparse
import base64
import io
import json
import os
import tarfile
import wave
from pathlib import Path


def encode_lossless(data):
    with wave.open(io.BytesIO(data), "rb") as clip:
        if (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) != (1, 2, 16000):
            raise ValueError("Unexpected audio format")
        frames = clip.getnframes()
        if frames <= 0 or len(clip.readframes(frames)) != frames * clip.getsampwidth():
            raise ValueError("Incomplete PCM audio")
    return base64.b64encode(data).decode("ascii")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    template = Path(__file__).with_name("listener.html").read_text(encoding="utf8")
    args.directory.mkdir(exist_ok=True, parents=True)
    (args.directory / "答卷回收").mkdir(exist_ok=True)
    with tarfile.open(args.bundle, "r:gz") as archive:
        audio = {Path(member.name).name: encode_lossless(archive.extractfile(member).read())
                 for member in archive.getmembers() if member.name.startswith("audio/") and member.name.endswith(".wav")}
        trials = json.load(archive.extractfile("trials.json"))
    if len(trials) != 1200 or len(audio) != 120:
        raise ValueError("Unexpected ABX source inventory")
    for person in range(1, 21):
        rows = sorted((row for row in trials if row["participant"] == person), key=lambda row: row["trial"])
        if [r["trial"] for r in rows] != list(range(1, 61)):
            raise ValueError(f"Incomplete listener {person}")
        clips = []
        for row in rows:
            a, b, x = [audio[n] for n in row["audio"]]
            if x not in (a, b):
                raise ValueError("X is not one of the presented signals")
            clips.append([a, b, x])
        page = template.replace("__NUMBER__", f"{person:02}").replace("__ID__", str(person))
        filename = args.directory / f"听者{person:02}.html"
        temp = filename.with_suffix(".tmp")
        temp.write_text(page.replace("__AUDIO__", json.dumps(clips, separators=(",", ":"))), encoding="utf8")
        os.replace(temp, filename)
    print("Prepared 20 standalone pages. Each contains 60 trials with losslessly verified audio.")


if __name__ == "__main__":
    main()
