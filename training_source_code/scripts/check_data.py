"""Run from the project root. Optional --md5 reads all 37 GB."""
import hashlib
import sys
from pathlib import Path

import numpy as np

for name, rows, expected in [
    ("bank.npy", 1168000, "482f70fbda3f6a380c3a2cbce7c58dfc"),
    ("mixed.npy", 960, "f0ce463a1d22681bc4d5a3238be3bdc2"),
]:
    p = Path("dataset") / name
    x = np.load(p, mmap_mode="r", allow_pickle=False)
    if x.shape != (rows, 16000) or x.dtype != np.int16 or p.stat().st_size != rows * 32000 + 128:
        raise ValueError(f"{p} shape/dtype/size mismatch")
    if "--md5" in sys.argv:
        digest = hashlib.md5()
        with p.open("rb") as f:
            for block in iter(lambda: f.read(8 * 1024 ** 2), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"{p} MD5 mismatch")
    print("OK", p, x.shape, x.dtype)
