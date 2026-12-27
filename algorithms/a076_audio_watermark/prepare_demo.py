"""Prepare reproducible local fixtures from the repository's public samples."""

import json
from pathlib import Path
import shutil

import numpy as np

from crop_extract import m_sequence
from watermark import chaotic_mask, read_bits, read_wav, write_bits, write_wav


def prepare():
    root = Path(__file__).resolve().parent
    repository = root.parents[1]
    config = json.loads((repository / "public/methods/a076_audio_watermark.json").read_text(encoding="utf-8-sig"))
    samples = repository / "public/samples/a076_audio_watermark"
    for source, target in [
        (samples / "original.wav", root / "data/original/original.wav"),
        (samples / "marked.wav", root / "data/watermarked/marked.wav"),
    ]:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
    watermark = root / "watermark/watermark.txt"
    watermark.parent.mkdir(parents=True, exist_ok=True)
    if not watermark.exists():
        watermark.write_text(config["examples"][0]["parameters"]["watermark_bits"], encoding="ascii")
    key = root / "crop_key.txt"
    if not key.exists():
        write_bits(key, read_bits(watermark) ^ chaotic_mask() ^ m_sequence(np.ones(13, dtype=np.uint8)))
    audio = read_wav(root / "data/watermarked/marked.wav")
    cropped = root / "data/cropped"
    cropped.mkdir(parents=True, exist_ok=True)
    for filename, start, end in [
        ("marked_remove_start.wav", 5, 30),
        ("marked_middle.wav", 10, 20),
        ("marked_remove_end.wav", 0, 25),
        ("marked_beginning.wav", 0, 10),
        ("marked_ending.wav", 20, 30),
    ]:
        target = cropped / filename
        if not target.exists():
            write_wav(target, audio[start * 44100:end * 44100])


if __name__ == "__main__":
    prepare()
    print("Demo files prepared from repository samples.")
