"""Offline consistency checks. Run from the repository root with python e20/check.py."""
from shared import BASE
import csv
import json
import math
from statistics import mean

import interface20 as api
import numpy as np
import train20 as trainer

ROOT = api.ROOT
RESULTS = ROOT.parent / "results"


def read_rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_summary():
    details = read_rows("by_seed.csv")
    summary = read_rows("summary.csv")
    assert len(details) == 40 and len(summary) == 4
    assert {r["group"] for r in summary} == set(api.GROUPS[:4])
    for total in summary:
        group = total["group"]
        parts = [r for r in details if r["group"] == group]
        assert int(total["epoch"]) == 20 and int(total["seeds"]) == len(parts) == 10
        assert sorted(int(r["seed"]) for r in parts) == list(range(121, 131))
        for r in parts:
            entry, _ = api.model(group, int(r["seed"]))
            assert entry["sha256"] == r["weights_sha256"] and int(r["epoch"]) == 20
            assert int(r["images"]) == 344 and int(r["bits"]) == 344 * 1024
            assert math.isclose(-10 * math.log10(float(r["mse"])), float(r["psnr_db"]))
        for col in ("bits", "errors", "images", "exact"):
            assert sum(int(r[col]) for r in parts) == int(total[col])
        assert math.isclose(float(total["mean_psnr"]), mean(float(r["psnr_db"]) for r in parts))
        assert math.isclose(float(total["ber_pct"]), 100 * int(total["errors"]) / int(total["bits"]))
    print("OK 40 checkpoints and 4 reported validation summaries")


def check_roundtrip():
    carrier = api.read(BASE / "demo20/carrier.wav")
    cases = json.loads((ROOT / "cases20.json").read_bytes())
    tested = set()
    for case in cases:
        meta = json.loads((ROOT / case["public"]).read_bytes())
        group, seed = meta["group"], meta["seed"]
        bits = np.fromfile(BASE / f"demo20/payload_{seed}.bin", dtype="u1")
        marked, public = api.embed(carrier, bits, seed, group)
        assert public == meta, (group, seed, "metadata mismatch")
        np.testing.assert_array_equal(marked, api.read(ROOT / case["wav"]))
        final, raw, _, residual = api.extract(marked, public)
        np.testing.assert_array_equal(final, bits)
        assert api.sha(final.tobytes()) == case["prediction_sha256"]
        assert api.sha(raw.tobytes()) == case["raw_sha256"]
        assert residual == case["residual"]
        tested.add((group, seed))
        print("OK", group, seed, "0/1024 bit errors")
    assert len(cases) == 8 and tested == {(g, s) for g in api.GROUPS[:4] for s in (121, 129)}


def check_update():
    # Exercise a single training batch in memory, without replacing any checkpoint.
    x = api.read(BASE / "demo20/carrier.wav").astype(float) / 32768
    row, _ = api.model("main", 121)
    blocks, labels, _, _ = trainer.example((x, "demo", "carrier", 0), 121, 123,
                                          "main", np.array(row["position"]))
    weights = trainer.network.init(121)
    updated = trainer.a_cpu.bounded_update(weights, blocks, labels, np.random.default_rng(1178),
                                           trainer.a_cpu.predict)
    probs = trainer.a_cpu.predict(blocks, updated)
    assert probs.shape == labels.shape and np.isfinite(probs).all()
    np.testing.assert_allclose(probs, trainer.network.predict(blocks, updated),
                               rtol=1e-5, atol=1e-6)
    print("OK single training batch, CPU and reference inference")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Checks require Python without -O")
    check_summary()
    check_roundtrip()
    check_update()
    print("PASS")
