"""Read validated PCM16 data without implicit transcript normalization."""

from array import array
import json
from pathlib import Path
import sys
import wave
import torch


def load_manifest(path):
    path = Path(path).resolve()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty manifest")
    for row in rows:
        row["audio"] = str((path.parent / row["audio"]).resolve())
    return rows


def read_wave(path, device="cpu"):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, 16000, "NONE"):
            raise ValueError(f"{path}: expected mono PCM16 / 16kHz")
        count = wav.getnframes()
        raw = wav.readframes(count)
        if count == 0 or len(raw) != count * 2:
            raise ValueError(f"{path}: empty or truncated waveform")
    samples = array("h", raw)
    if sys.byteorder != "little":
        samples.byteswap()
    return torch.tensor(samples, dtype=torch.float32, device=device)
