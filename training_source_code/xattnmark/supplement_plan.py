"""Independent, idempotent 137-unit evaluation schedule for the Full supplement."""
import json

from .common import MANIFEST, digest, result, valid

SNR = range(10, 51, 5)
ALPHA = range(16)
POOLS = (100, 1000, 10000)
GRID = {
    "white_noise": [0.001, 0.01, 0.05, 0.1, 0.5, 1],
    "pink_noise": [0.001, 0.01, 0.05, 0.1, 0.5, 1],
    "mp3": [12, 24, 32, 64, 128, 256],
    "aac": [12, 24, 32, 64, 128, 256],
    "resample": [16000, 32000, 64000, 128000, 256000, 512000, 1024000],
    "highpass": [500, 1000, 2000, 3000, 4000],
    "lowpass": [500, 1000, 1500, 2000, 2500],
    "speed": [0.5, 0.75, 1, 1.25, 1.5, 2],
    "boost": [20, 40, 60, 80, 90],
    "duck": [20, 40, 60, 80, 90],
    "encodec": [2, 4, 8, 16, 32],
    "echo": [0.1, 0.2, 0.3, 0.4, 0.5],
}


def units():
    jobs = ["examples", "ours_10", "as_10000", "as_10", "as_100", "as_1000", "search"]
    for i in ALPHA:
        if i < len(SNR):
            jobs += [f"snr_{m}_{SNR[i]}" for m in ("ours", "as")]
        if i != 10:
            jobs += [f"alpha_{i}_{n}" for n in POOLS]
        jobs += [f"grid_{e}_{i}" for e, v in GRID.items() if i < len(v)]
    return jobs


def location(run):
    base = result(run, "full")
    return base, run / "supplement" / (base.name + "-" + digest(MANIFEST)[:12])


def finished(folder):
    return valid(folder, "unit") and all(
        valid(folder, k) for k in json.loads((folder / "index.json").read_text(encoding="utf-8"))["parts"]
    )
