"""Table 4 perceptual audio quality metrics (CPU-only)."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np

from .common import QUALITY as GROUPS, seal, valid, write

FIELDS = ["SI-SNR", "PESQ", "STOI", "ViSQOL", "L(delta_w)"]
TEST = Path("paper_eval/test_5s.npy")


def setup():
    global meter, api
    import pyloudnorm
    from visqol import VisqolApi

    meter = pyloudnorm.Meter(16000)
    api = VisqolApi()
    api.create(mode="audio")


def measure(pair):
    from pesq import NoUtterancesError, pesq
    from pystoi import stoi
    from scipy.signal import resample_poly

    x, y = pair
    a, b = (v.astype(np.float64) - v.mean(dtype=np.float64) for v in pair)
    target = a * (a @ b) / (a @ a)
    noise = b - target
    ratio = (target @ target) / max(noise @ noise, 1e-20)
    ref, deg = (resample_poly(v, 3, 1).astype(np.float32) for v in pair)
    try:
        score = pesq(16000, x, y, "wb")
    except NoUtterancesError:
        score = None
    values = [
        10 * np.log10(ratio),
        score,
        stoi(x, y, 16000, extended=False),
        api.measure_from_arrays(ref, deg, sample_rate=48000).moslqo,
        meter.integrated_loudness(y - x),
    ]
    return [float(v) if v is not None and np.isfinite(v) else None for v in values]


def run(out, group):
    out = Path(out)
    test = np.load(TEST)
    y = np.load(out / (group + "_wm.npy"))
    if y.shape != test.shape or not np.isfinite(y).all():
        raise ValueError(group)
    scores = []
    with ProcessPoolExecutor(max_workers=4, initializer=setup) as executor:
        for i in range(0, 100, 10):
            key = "clips" + str(i)
            p = out / (key + ".json")
            if not valid(out, key):
                chunk = list(
                    executor.map(measure, zip(test[i : i + 10].astype(np.float32) / 32768, y[i : i + 10]))
                )
                write(p, chunk)
                seal(out, key, [p.name])
            scores.extend(json.loads(p.read_text(encoding="utf-8")))
    a = np.asarray(scores, dtype=float)
    mean = [float(np.nanmean(col)) if np.isfinite(col).any() else None for col in a.T]
    p = out / (group + "_quality.json")
    write(p, dict(fields=FIELDS, values=scores, individual_means=mean, valid=np.isfinite(a).sum(0).tolist()))
    seal(out, "quality", [p.name])


def aggregate(root):
    root = Path(root)
    rows = []
    raw = {
        g: np.asarray(json.loads((root / (g + "_quality.json")).read_text(encoding="utf-8"))["values"], dtype=float)
        for g in GROUPS
    }
    ok = np.isfinite(np.stack(list(raw.values()))).all(axis=0)
    counts = dict(zip(FIELDS, ok.sum(axis=0).tolist()))
    (root / "Table4_counts.json").write_text(json.dumps(counts), encoding="utf-8")
    print("Common valid counts", counts, flush=True)
    if not ok.any(axis=0).all():
        raise ValueError("Missing metric")
    for group, data in raw.items():
        rows.append([group, *[data[ok[:, i], i].mean() for i in range(len(FIELDS))]])
        print(rows[-1], flush=True)
    with (root / "Table4.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["Model", *FIELDS], *rows])


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
