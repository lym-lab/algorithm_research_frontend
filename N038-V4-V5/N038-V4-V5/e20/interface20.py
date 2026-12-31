"""V4/V5 sender and receiver with the same E20 inference weights."""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.io import wavfile

import a_cpu
import codec4
import codec5
from frozen_interface import waveform, load_weights

ROOT = Path(__file__).resolve().parent
VERSION = "N038-A-E20-v1"
PROFILE_V5 = "N038-E20-lowband-96-v1"
CODECS = {"v4": codec4, "v5": codec5}
GROUPS = tuple(CODECS)


def sha(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=10)
def shared_model(seed):
    table = json.loads((ROOT / "frozen20.json").read_bytes())
    if table["version"] != VERSION or table["epoch"] != 20:
        raise ValueError("Incorrect model index")
    row = table["models"]["main"][str(seed)]
    # Use the same external E20 store as the HTTP service.
    store = Path(os.environ.get("N038_MODEL_DIR", Path.home() / ".n038" / "e20"))
    path = store / row["path"]
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing E20 checkpoint: {path}. Run algorithms/n038_audio/e20/"
            "install_weights.py with the external E20 ZIP from the repository root."
        )
    return row, load_weights(path, row["sha256"])


def model(group, seed):
    if group not in GROUPS or seed not in range(121, 131):
        raise ValueError("Expected v4 or v5 and seed 121 through 130")
    return shared_model(int(seed))


def embed(samples, bits, seed, group):
    x = waveform(samples)
    b = np.asarray(bits)
    if b.shape != (1024,) or not np.isin(b, [0, 1]).all():
        raise ValueError("Expected 1024 binary values")
    row, _ = model(group, seed)
    marked, bitmap = CODECS[group].embed(x, b)
    public = dict(map=bitmap.hex(), version=VERSION, epoch=20, seed=int(seed),
                  group=group, model_sha256=row["sha256"], csvd_frame_selection=False)
    if group == "v5":
        public["profile"] = PROFILE_V5
    return marked, public


def extract(received, public, padded=False):
    if public.get("version") != VERSION or public.get("epoch") != 20:
        raise ValueError("Unsupported protocol")
    group = public["group"]
    row, weights = model(group, public["seed"])
    if row["sha256"] != public["model_sha256"]:
        raise ValueError("Mismatched model")
    if group == "v5" and public.get("profile") != PROFILE_V5:
        raise ValueError("Mismatched low-band profile")
    return CODECS[group].extract(waveform(received), bytes.fromhex(public["map"]),
                                 lambda a: a_cpu.predict(a, weights), padded=padded)


def read(path):
    rate, x = wavfile.read(path)
    if rate != 16000 or x.dtype != np.int16 or x.ndim != 1:
        raise ValueError("Expected mono PCM16 WAV at 16 kHz")
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="cmd", required=True)
    sender = modes.add_parser("embed")
    sender.add_argument("group", choices=GROUPS)
    sender.add_argument("seed", type=int, choices=range(121, 131))
    for name in ("wav", "bits", "marked", "public"):
        sender.add_argument(name, type=Path)
    receiver = modes.add_parser("read")
    for name in ("wav", "public", "prediction"):
        receiver.add_argument(name, type=Path)
    receiver.add_argument("--padded", action="store_true")
    args = parser.parse_args()
    if args.cmd == "embed":
        if args.marked.exists() or args.public.exists() or args.marked.resolve() == args.public.resolve():
            parser.error("Choose two distinct new output paths")
        y, meta = embed(read(args.wav), np.fromfile(args.bits, dtype="u1"), args.seed, args.group)
        with args.marked.open("xb") as f:
            wavfile.write(f, 16000, y)
        with args.public.open("x", encoding="utf8") as f:
            json.dump(meta, f, indent=2)
    else:
        bits, _, steps, residual = extract(read(args.wav), json.loads(args.public.read_bytes()), args.padded)
        with args.prediction.open("xb") as f:
            f.write(bits.tobytes())
        print("steps", steps, "residual", residual)


if __name__ == "__main__":
    main()
