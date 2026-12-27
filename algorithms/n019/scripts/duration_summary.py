from pathlib import Path as P
import numpy as np, json
import os

w = P(os.environ["N019_OFFICIAL_RUNS"]) / "duration_check"
r = P(os.environ["N019_OFFICIAL_DATA"]) / "libri_test"
a = [json.loads(x) for x in (r / "units/unit_records.jsonl").read_text().splitlines()]
d = np.load(w / "qa/duration.npz")
m = d["mat"].astype("int64")
n = d["size"]
starts = np.r_[0, n.cumsum()[:-1]]
t = np.add.reduceat(m, starts, axis=1)
sp = np.array([x["speaker"] for x in a])
names = np.unique(sp)
print(
    "counts",
    len(set(d["targets"][:, 0])),
    n.sum(),
    t[0].sum(),
    [int(t[i].sum()) for i in [0, 1, 2, 11]],
    "changed",
    [(m[k] != m[0]).sum() for k in [1, 2, 11]],
)
print(
    "trial and enrollment",
    [
        (
            g,
            len(
                set(
                    x["speaker"]
                    for x in a
                    if x["gender"] == g and "enroll" in x["subsets"][0]
                )
            ),
        )
        for g in "fm"
    ],
)
print(
    "by utterance median",
    np.median(n),
    np.median(t[0]),
    np.round(np.percentile(t[0] * 0.02, [25, 50, 75]), 3),
)
print("absolute shift", [(np.abs(t[k] - t[0]) > 0.1 * t[0]).sum() for k in [1, 2, 11]])
print(
    "example",
    a[1519]["id"],
    t[:, 1519],
    d["targets"][1519],
    m[:, starts[1519] : starts[1519] + 12][[0, 1, 2, 11]],
)
for off in [3, 12]:
    print("branch", off)
    tt = t[off : off + 8]
    print("range", np.percentile(np.ptp(tt, 0) * 100 / tt.mean(0), [25, 50, 75, 90]))
    for k in [1, 2, 4]:
        v = []
        b = []
        for q in [0, 4]:
            ix = np.argmin(abs(tt[q : q + k] - t[1]), axis=0) + q
            v.append(tt[ix, np.arange(len(n))])
            b.append(m[ix.repeat(n) + off, np.arange(n.sum())])
        x = np.abs(v[0] - v[1]) * 0.02
        dev = np.abs((np.array(v) - t[0]) / t[0]) * 100
        print(
            k,
            np.round(
                [
                    x.mean(),
                    np.median(x),
                    np.quantile(x, 0.9),
                    (x > 0.5).sum(),
                    100 * (x > 0.5).mean(),
                    np.mean(np.abs(b[0] - b[1])) * 20,
                    np.mean(dev),
                    np.mean(np.abs(np.array(b) - m[0])) * 20,
                ],
                4,
            ),
        )
        if k == 1:
            ref = x
        else:
            diff = np.array([np.mean((ref - x)[sp == s]) for s in names])
            sel = np.random.default_rng(20261224).integers(0, 40, size=(10000, 40))
            print(
                "delta",
                diff.mean(),
                np.quantile(diff[sel].mean(1), [0.025, 0.975]),
                sum(diff > 0),
                "overall reduction %",
                100 * (1 - x.mean() / ref.mean()),
                "share lower",
                np.mean(x < ref),
            )
        print("example", [i[1519] for i in v])
