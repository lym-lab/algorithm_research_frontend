"""Offline consistency checks. Run from the repository root with python e20/check.py."""
import json
import interface20 as api
import numpy as np
import train20 as trainer

ROOT = api.ROOT


def check_weights():
    for seed in range(121, 131):
        v4, _ = api.model("v4", seed)
        v5, _ = api.model("v5", seed)
        assert v4 == v5
    print("OK 10 shared E20 checkpoints")


def check_roundtrip():
    carrier = api.read(ROOT / "demo20/carrier.wav")
    cases = json.loads((ROOT / "cases20.json").read_bytes())
    tested = set()
    for case in cases:
        meta = json.loads((ROOT / case["public"]).read_bytes())
        group, seed = meta["group"], meta["seed"]
        bits = np.fromfile(ROOT / f"demo20/payload_{seed}.bin", dtype="u1")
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
    assert len(cases) == 4 and tested == {(g, s) for g in api.GROUPS for s in (121, 129)}


def check_update():
    # Exercise a single training batch in memory, without replacing any checkpoint.
    x = api.read(ROOT / "demo20/carrier.wav").astype(float) / 32768
    row, _ = api.model("v4", 121)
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
    check_weights()
    check_roundtrip()
    check_update()
    print("PASS")
