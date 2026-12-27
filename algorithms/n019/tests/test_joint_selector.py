import numpy as np
import pytest

from n019.joint_selector import JointSelector, unit


def features(seed):
    rng = np.random.default_rng(seed)
    return {k: rng.normal(size=(7, d)) for k, d in (("nt", 250), ("ecapa", 192))}


def test_history():
    sel = JointSelector.frozen()
    x = features(2)
    first = sel.select(x)
    for k in x:
        np.testing.assert_allclose(sel.history[k][1], unit(x[k])[1 + first["selected"]])
    later = sel.select(x)
    assert first["C"] != later["C"]
    sel.reset()
    assert sel.select(x) == first


def test_gate():
    sel = JointSelector.frozen()
    switches = 0
    for i in range(120):
        r = sel.select(features(i))
        a, b, c = (r[k] for k in "ABC")
        j, k = np.argmin(c), np.argmin(b)
        switch = a[k] < a[j] and c[k] <= c[j] + 0.10
        assert r["selected"] == (k if switch else j)
        switches += int(switch)
    assert switches > 0


def test_invalid():
    sel = JointSelector.frozen()
    f = features(0)
    f["ecapa"][2] = 0
    with pytest.raises(ValueError):
        sel.select(f)
    assert sel.count == 0 and not sel.history
