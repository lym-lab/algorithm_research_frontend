"""CPU-only aggregation after all five training arms complete."""
import json
from pathlib import Path
import shutil
import sys
import time

from . import plots, quality
from .audit import audit, summarize
from .common import ARCH, ARMS, ORDER, QUALITY, archive, archive_ok, digest, result, write


def finish(run):
    dst = run / "summary"
    dst.mkdir(exist_ok=True)
    state = dict(models={}, started=time.time())
    for arm in ARMS:
        out = result(run, arm)
        if not archive_ok(run, arm, out):
            raise RuntimeError("Missing verified report: " + arm)
        state["models"][arm] = json.loads((out / "archive.done").read_text(encoding="utf-8"))
        names = (
            (ORDER if arm == "full" else [])
            + ([arm + "_curve"] if arm in ARCH else [])
            + ([arm + "_quality"] if arm in QUALITY else [])
        )
        for name in names:
            shutil.copyfile(out / (name + ".json"), dst / (name + ".json"))
    final = Path("returns") / (run.name + "-summary.tar.gz")
    receipt = dst / "archive.done"
    if receipt.is_file() and final.is_file():
        try:
            old = json.loads(receipt.read_text(encoding="utf-8"))
            if old["models"] == state["models"] and digest(final) == old["sha256"]:
                print("Verified existing summary", final)
                return
        except (KeyError, ValueError):
            pass
    audit(run, ARMS, state)
    summarize(run, ARMS, dst)
    quality.aggregate(dst)
    plots.figures(dst)
    plots.quality(dst)
    plots.curves(dst)
    state.update(status="ok", finished=time.time())
    write(dst / "status.json", state)
    archive(run, "summary", [(f, f.name) for f in dst.iterdir() if f.suffix in (".json", ".csv", ".svg")])
    write(receipt, dict(models=state["models"], sha256=digest(final)))


if __name__ == "__main__":
    finish(Path(sys.argv[1]))
