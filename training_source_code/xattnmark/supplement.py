"""Aggregate matched, complete supplement units and build the return archive."""
import csv
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .common import ORDER, archive, write
from .supplement_plan import ALPHA, GRID, POOLS, SNR, finished, location, units
from .svg_panels import plots

METHODS = {"ours": "XAttnMark", "as": "AudioSeal"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(dst, name, rows):
    with (dst / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def metrics(rows):
    return dict(
        detection=mean(r["acc"] for r in rows),
        att=mean(r["att"] for r in rows),
        joint=mean(r["joint"] for r in rows),
        valid_edits=sum(r["att"] is not None for r in rows),
    )


def compare(primary, root, dst):
    rows = []
    for model in METHODS:
        for n in (10, *POOLS):
            if model == "ours" and n != 10:
                a = [read(primary / f"{edit}_N{n}.json") for edit in ORDER]
            else:
                a = [read(root / f"{model}_{n}" / (edit + ".json")) for edit in ORDER]
            data = metrics(a)
            rows.append(
                dict(method=METHODS[model], N=n, FAR=1 - data["att"] if data["att"] is not None else None, **data)
            )
    table(dst, "Table5_MusicCaps", rows)
    return rows


def paired(primary, root, dst):
    from scipy.stats import binomtest, wilcoxon
    from .evaluate import POPCOUNT

    rows = []
    mixed = []

    def summarize(edit, m):
        a, b, u, v = m.T
        ab = int(np.sum(a > b))
        ba = int(np.sum(b > a))
        p = float(binomtest(ab, ab + ba).pvalue) if ab + ba else 1.0
        q = float(wilcoxon(u - v, method="approx").pvalue) if np.any(u != v) else 1.0
        rows.append(
            dict(
                edit=edit,
                count=len(a),
                ours_att=float(a.mean()),
                as_att=float(b.mean()),
                only_ours=ab,
                only_as=ba,
                McNemar_p=p,
                ours_bit=float(u.mean()),
                as_bit=float(v.mean()),
                Wilcoxon_p=q,
                McNemar_sig=p < 0.05,
                Wilcoxon_sig=q < 0.05,
            )
        )

    def outcomes(z, uniform):
        pred = z["pred"]
        truth = z["truth"]
        pool = z["pool"]
        errors = POPCOUNT[pred ^ truth]
        win = np.empty(len(pred), bool)
        for i in range(0, len(pred), 256):
            sl = slice(i, i + 256)
            d = POPCOUNT[pred[sl, None] ^ pool[None, :]]
            minimum = d.min(1)
            best = d == minimum[:, None]
            rank = (best & (pool[None, :] < truth[sl, None])).sum(1)
            win[sl] = (errors[sl] == minimum) & (rank == (uniform[sl] * best.sum(1)).astype(int))
        return win, 1 - errors.astype(float) / 16

    for i, edit in enumerate(ORDER):
        with np.load(primary / f"{edit}_N10000.npz") as a, np.load(root / "as_10000" / (edit + ".npz")) as b:
            if any(not np.array_equal(a[k], b[k]) for k in ["clip", "pool", "truth"]):
                raise ValueError("Mismatched pair identities " + edit)
            if len(a["clip"]) != 10000:
                raise ValueError("Incomplete " + edit)
            uniform = np.random.default_rng(119 + i).random(len(a["clip"]))
            x, u = outcomes(a, uniform)
            y, v = outcomes(b, uniform)
            m = np.column_stack((x, y, u, v))
            summarize(edit, m)
            mixed.append(m)
    summarize("Mixed of All", np.vstack(mixed))
    table(dst, "Table13", rows)


def draw(root, base, dst):
    for name in ("Figure11.svg", "Figure12.svg", "sample.json"):
        shutil.copyfile(root / "examples" / name, dst / name)
    table(dst, "Table12", read(root / "examples/stats.json"))
    t5 = compare(base, root, dst)
    paired(base, root, dst)
    t8 = []
    for key in read(root / "search/index.json")["parts"]:
        obj = read(root / "search" / (key + ".json"))
        trials = obj.pop("rows")
        t8.append(
            dict(
                **obj,
                count=len(trials),
                seconds=mean(r["sec"] for r in trials),
                success=mean(r["credit"] for r in trials),
                FPR=mean(r["fp"] for r in trials),
                joint=mean(r["hit"] * r["credit"] for r in trials),
                hits=sum(r["hit"] for r in trials),
                conditional=mean(r["credit"] for r in trials if r["hit"]),
                rate_mae=mean(abs(r["speed"] * r["rate"] - 1) for r in trials),
            )
        )
    table(dst, "Table8", t8)
    t9 = []
    panels = []
    units9 = [
        "Standard deviation",
        "Standard deviation",
        "Requested kbps",
        "Requested kbps",
        "Intermediate kHz",
        "Cutoff Hz",
        "Cutoff Hz",
        "Speed factor",
        "Boost (%)",
        "Reduction (%)",
        "Codebooks",
        "Delay (s)",
    ]
    for edit, unit in zip(GRID, units9):
        cases = [read(root / f"grid_{edit}_{j}" / (edit + ".json")) for j in range(len(GRID[edit]))]
        t9.extend(cases)
        series = [
            (label, [(r["value"] / (1000 if edit == "resample" else 1), r[k]) for r in cases])
            for label, k in [("Detection", "acc"), ("Attribution", "att")]
        ]
        panels.append(
            (
                edit.replace("_", " ").title(),
                unit,
                series,
                "log" if edit in ("white_noise", "pink_noise", "aac", "mp3", "encodec", "resample") else "linear",
            )
        )
    table(dst, "Figure9", t9)
    table(
        dst,
        "Figure9_validation_diagnostic",
        [
            {k: r[k] for k in ("edit", "value", "threshold", "acc", "auc", "validation_threshold", "validation_acc", "hits")}
            for r in t9
        ],
    )
    plots(dst / "Figure9.svg", "Figure 9    /    Editing strength    /    MusicCaps, N = 10,000", panels, 3)

    t10 = []
    pools = []
    for a in ALPHA:
        block = []
        for n in POOLS:
            edits = (
                [read(base / f"{e}_N{n}.json") for e in ORDER]
                if a == 10
                else [read(root / f"alpha_{a}_{n}" / (e + ".json")) for e in ORDER]
            )
            block.append(dict(alpha=a / 10, N=n, **metrics(edits)))
        pools.extend(block)
        t10.append(
            dict(
                alpha=a / 10,
                **{k: mean(r[k] for r in block) for k in ["detection", "att", "joint"]},
                valid_cells=sum(r["valid_edits"] for r in block),
            )
        )
    table(dst, "Figure10_by_pool", pools)
    table(dst, "Figure10_strength", t10)
    plots(
        dst / "Figure10_strength.svg",
        "Figure 10c–d    /    Strength    /    Mean across three user pools",
        [
            (label, "Watermark strength α", [("XAttnMark", [(r["alpha"], r[k]) for r in t10])], "linear")
            for k, label in [("att", "Attribution"), ("detection", "Detection")]
        ],
    )

    t15 = []
    for s in SNR:
        scores = [read(root / f"snr_{m}_{s}" / "quality.json") for m in METHODS]
        if scores[0]["indices"] != scores[1]["indices"]:
            raise ValueError("Mismatched PESQ examples")
        ok = np.isfinite(np.array([q["pesq"] for q in scores], float)).all(0)
        if not ok.any():
            raise ValueError("No paired PESQ clips")
        for (m, label), q in zip(METHODS.items(), scores):
            edits = [read(root / f"snr_{m}_{s}" / (e + ".json")) for e in ORDER]
            t15.append(
                dict(
                    method=label,
                    target_snr=s,
                    actual_snr=mean(q["snr"]),
                    pesq=float(np.asarray(q["pesq"], float)[ok].mean()),
                    valid_pesq=int(ok.sum()),
                    overload=q["overload"],
                    hits=sum(e["hits"] for e in edits),
                    total=sum(e["samples"] for e in edits),
                    **metrics(edits),
                )
            )
    table(dst, "Figure15", t15)

    def curves(x, y):
        return [(label, [(r[x], r[y]) for r in t15 if r["method"] == label]) for label in METHODS.values()]

    trade = ("Attribution vs perceptual quality", "PESQ-WB", curves("pesq", "att"), "reverse")
    plots(
        dst / "Figure15.svg",
        "Figure 15    /    Equal SNR constraints    /    N = 10,000",
        [trade, ("Perceptual quality vs SNR", "Target SNR (dB)", curves("target_snr", "pesq"), "quality")],
    )

    overall = []
    for label in METHODS.values():
        group = [r for r in t5 if r["method"] == label and r["N"] != 10]
        overall.append(dict(method=label, detection=group[-1]["detection"], att=mean(r["att"] for r in group)))
    table(dst, "Figure1_overall", overall)
    table(dst, "Figure1_tradeoff", t15)
    plots(
        dst / "Figure1.svg",
        "Figure 1    /    MusicCaps    /    Two-method comparison",
        [
            trade,
            (
                "Overall performance",
                "1 = Detection      2 = Attribution",
                [(r["method"], [(1, r["detection"]), (2, r["att"])]) for r in overall],
                "linear",
            ),
        ],
    )


def finish(run):
    base, root = location(run)
    dst = root / "report"
    dst.mkdir(exist_ok=True, parents=True)
    missing = [u for u in units() if not finished(root / u)]
    meta = dict(
        missing=missing,
        full=read(base / "full.json")["sha256"],
        tasks=len(units()),
        status="partial" if missing else "ok",
        time=time.time(),
    )
    if not missing:
        try:
            draw(root, base, dst)
        except Exception:
            import traceback

            meta.update(status="failed", error=traceback.format_exc())
            print(meta["error"], flush=True)
    write(dst / "status.json", meta)
    files = [
        (p, p.name if p.parent == dst else "raw/" + p.relative_to(root).as_posix())
        for p in root.rglob("*")
        if p.is_file() and p.suffix in (".npz", ".json", ".svg", ".csv") and p.name != "full.json"
    ]
    files.extend((p, "logs/" + p.name) for p in run.glob("extra-*.log"))
    files.extend((p, "primary/" + p.name) for p in base.iterdir() if p.suffix in (".json", ".npz") and "_N" in p.stem)
    files.extend((p, p.name) for p in [Path("README.md"), run / "queue_status.json"] if p.exists())
    tag = "supplement" if meta["status"] == "ok" else "supplement-partial"
    archive(run, tag, files)
    if meta["status"] != "ok":
        raise RuntimeError(meta)


if __name__ == "__main__":
    finish(Path(sys.argv[1]))
