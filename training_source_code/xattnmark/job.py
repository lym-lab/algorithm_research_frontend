"""Single-arm worker: train -> evaluate -> quality -> report -> export EMA archive."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from .audit import audit, summarize
from .common import ARCH, ORDER, QUALITY, archive, archive_ok, digest, result, valid, write


def complete(run, arm):
    try:
        return (
            (run / arm / "checkpoint_last.pt").is_file()
            and json.loads((run / arm / "complete.json").read_text(encoding="utf-8"))["step"] == 73000
        )
    except (OSError, ValueError, KeyError):
        return False


def gpu_keys(arm):
    return (["curve"] if arm in ARCH else []) + (["audio"] if arm in QUALITY else []) + (ORDER if arm == "full" else [])


def report(run, arm, out, state):
    if not all(valid(out, k) for k in gpu_keys(arm)) or (arm in QUALITY and not valid(out, "quality")):
        raise RuntimeError("Incomplete evaluation")
    if json.loads((out / (arm + ".json")).read_text(encoding="utf-8"))["sha256"] != digest(
        run / arm / "checkpoint_last.pt"
    ):
        raise RuntimeError("Model changed during evaluation")
    audit(run, [arm], state)
    summarize(run, [arm], out)
    with (out / "evaluation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scope", "item", "metric", "value"])
        if arm in QUALITY:
            q = json.loads((out / (arm + "_quality.json")).read_text(encoding="utf-8"))
            for key, value, n in zip(q["fields"], q["individual_means"], q["valid"]):
                w.writerow(["Table4_individual", arm, key, value])
                w.writerow(["Table4_valid", arm, key, n])
        if arm in ARCH:
            curve = json.loads((out / (arm + "_curve.json")).read_text(encoding="utf-8"))
            for e, v in curve["ema73k"].items():
                w.writerow(["Figure6_EMA73k", e, "bit_accuracy", v])
        if arm == "full":
            for e in ORDER:
                for k, v in json.loads((out / (e + ".json")).read_text(encoding="utf-8")).items():
                    w.writerow(["Table1_Figure5", e, k, v])
    write(out / "status.json", dict(state, status="ok", stage="complete", finished=time.time()))
    if arm == "full":
        from .plots import figures

        figures(out)
    files = [(f, arm + "/" + f.name) for f in (run / arm).iterdir() if f.suffix in (".json", ".csv", ".jsonl", ".log")]
    files.extend(
        (f, "evaluation/" + f.name)
        for f in out.iterdir()
        if f.suffix in (".json", ".npz", ".csv", ".svg") and not f.name.startswith("clips")
    )
    files.extend((p, p.name) for p in (run / (arm + ".log"), run / (arm + ".queue.log")) if p.exists())
    final = archive(run, arm, files)
    write(out / "archive.done", dict(sha256=digest(final), path=str(final)))


def execute(run, arm, state):
    stage_file = run / (arm + ".stage.json")

    def stage(name):
        state["stage"] = name
        write(stage_file, state)
        print(time.ctime(), arm, name, flush=True)

    if not complete(run, arm):
        stage("train")
        with (run / (arm + ".log")).open("a", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, "-u", "-m", "xattnmark.train", str(run), arm, "73000"],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    if not complete(run, arm):
        raise RuntimeError("Training did not reach 73000 steps")
    out = result(run, arm)
    out.mkdir(parents=True, exist_ok=True)
    state["eval_dir"] = str(out)
    if not (out / (arm + ".json")).is_file() or not all(valid(out, k) for k in gpu_keys(arm)):
        stage("gpu_eval")
        subprocess.run([sys.executable, "-u", "-m", "xattnmark.evaluate", str(run), arm, str(out)], check=True)
    if arm in QUALITY and not valid(out, "quality"):
        stage("cpu_quality")
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            PYTHONPATH=str((run / "quality_deps").resolve()) + os.pathsep + os.environ["PYTHONPATH"],
        )
        subprocess.run([sys.executable, "-u", "-m", "xattnmark.quality", str(out), arm], check=True, env=env)
    if not archive_ok(run, arm, out):
        stage("package")
        report(run, arm, out, state)
    else:
        print("Verified existing report", arm, flush=True)
    marker = run / "ema" / arm / "export.json"
    packed = Path("returns") / (run.name + "-" + arm + "-ema.tar.gz")
    if not (
        marker.is_file()
        and packed.is_file()
        and json.loads(marker.read_text(encoding="utf-8"))
        == dict(sha256=digest(packed), checkpoint_sha256=digest(run / arm / "checkpoint_last.pt"))
    ):
        stage("export_ema")
        subprocess.run(
            [sys.executable, "-u", "-m", "xattnmark.export", str(run), arm],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            check=True,
        )
    stage("complete")


if __name__ == "__main__":
    run = Path(sys.argv[1])
    arm = sys.argv[2]
    state = dict(arm=arm, gpu=os.environ["CUDA_VISIBLE_DEVICES"], started=time.time())
    try:
        execute(run, arm, state)
    except BaseException:
        state.update(status="failed", error=traceback.format_exc())
        write(run / (arm + ".stage.json"), state)
        files = [(p, p.name) for p in (run / (arm + ".stage.json"), run / (arm + ".queue.log"), run / (arm + ".log")) if p.exists()]
        files.extend((p, arm + "/" + p.name) for p in (run / arm).glob("*") if p.suffix in (".json", ".jsonl", ".log"))
        archive(run, arm + "-failed-" + str(time.time_ns()), files)
        raise
