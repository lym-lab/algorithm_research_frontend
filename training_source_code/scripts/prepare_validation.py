"""Build the source-disjoint 777-clip validation array.

Usage:
    python scripts/prepare_validation.py dataset/mixed.npy dataset/mixed_paper.npy
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:])
    meta_path = Path(__file__).resolve().parents[1] / "validation_index.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if hashlib.md5(source.read_bytes()).hexdigest() != meta["md5"]:
        raise ValueError("Wrong validation file")
    a = np.load(source, allow_pickle=False)[meta["indices"]]
    if hashlib.sha256(a).hexdigest() != meta["array_sha256"] or not a.any(axis=1).all():
        raise ValueError("Validation fingerprint failed")
    if target.exists():
        if not np.array_equal(a, np.load(target, allow_pickle=False)):
            raise FileExistsError(target)
    else:
        with target.open("xb") as f:
            np.save(f, a)
    print(target, a.shape, meta["counts"])
