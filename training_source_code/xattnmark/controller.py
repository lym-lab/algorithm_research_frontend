"""Three isolated GPU slots with inference priority and offline dependency setup."""
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile

from .common import ARMS, ORDER, archive, digest, write
from .job import complete

ASSETS = Path(__file__).parent / "assets"


def deps(run):
    target = run / "quality_deps"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if not (target / "ready").exists():
        print("Preparing offline quality dependencies...", flush=True)
        temp = Path(tempfile.mkdtemp(dir=run, prefix="deps-build-"))
        if sys.version_info[:2] != (3, 10):
            raise RuntimeError("Use the Ubuntu x86_64 Python 3.10 training image")
        headers = run / "python_include"
        with zipfile.ZipFile(ASSETS / "py310-headers.zip") as z:
            z.extractall(headers)
        env["CPATH"] = os.pathsep.join(
            [str(headers.resolve() / "python3.10"), str(headers.resolve())]
            + ([os.environ["CPATH"]] if os.environ.get("CPATH") else [])
        )
        env["PYTHONPATH"] = str(temp.resolve()) + os.pathsep + os.environ["PYTHONPATH"]
        pip = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-index",
            "--disable-pip-version-check",
            "--no-build-isolation",
            "--no-deps",
            "--target",
            str(temp),
        ]
        wheels = sorted(str(p) for p in Path("eval_deps").glob("*.whl"))
        tarballs = sorted(str(p) for p in Path("eval_deps").glob("*.tar.gz"))
        subprocess.run(pip + wheels, env=env, check=True)
        subprocess.run(pip + tarballs, env=env, check=True)
        subprocess.run(
            [sys.executable, "-c", "import pesq, pystoi; from xattnmark.quality import setup; setup()"],
            env=env,
            check=True,
        )
        (temp / "ready").touch()
        temp.rename(target)
    env["PYTHONPATH"] = str(target.resolve()) + os.pathsep + os.environ["PYTHONPATH"]
    subprocess.run(
        [sys.executable, "-c", "import pesq, pystoi; from xattnmark.quality import setup; setup()"],
        env=env,
        check=True,
    )


def check(run, cards):
    import encodec  # noqa: F401
    import numpy as np
    import torch
    import torchaudio  # noqa: F401

    if len(set(cards)) != 3 or len(cards) != 3 or torch.cuda.device_count() != 3:
        raise RuntimeError("Expected three GPUs")
    print("Verifying dataset MD5 (37 GB)...", flush=True)
    if not Path("weights/encodec_24khz-d7cc33bc.th").is_file() or not shutil.which("ffmpeg"):
        raise RuntimeError("Missing original EnCodec weights or ffmpeg")
    subprocess.run([sys.executable, "scripts/check_data.py", "--md5"], check=True)
    x = np.load("paper_eval/test_5s.npy", mmap_mode="r")
    if x.shape != (100, 80000) or x.dtype != np.int16:
        raise ValueError("Unexpected test set")
    required = 5 + sum(
        0
        if complete(run, a)
        else max(1, 9 - sum(f.stat().st_size for f in (run / a).glob("checkpoint_*.pt")) // 1024 ** 3)
        for a in ARMS
    )
    if shutil.disk_usage(run).free < required * 1024 ** 3:
        raise RuntimeError(f"Reserve {required} GiB")
    if (
        digest(Path("weights/encodec_24khz-d7cc33bc.th"))
        != "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"
    ):
        raise ValueError("Wrong EnCodec weights")
    deps(run)


def schedule(run, cards, state, spawn):
    """Three training slots -> Full-dependent supplement -> remaining two arms."""
    from .supplement_plan import finished, location, units

    pending = ["full", "no_temporal", "no_gamma"]
    later = ["no_crossattn", "no_tf"]
    active = {}
    jobs = state["jobs"] = {}
    extra = state["supplement"] = {}
    backlog = None
    pack = None
    failures = []
    tries = {}
    durations = json.loads((ASSETS / "durations.json").read_text(encoding="utf-8"))
    strict = os.getenv("STRICT_INFERENCE_FIRST", "0") == "1"
    scale = []

    def remaining():
        factor = max(0.5, min(4.0, statistics.median(scale))) if scale else 1.0
        todo = sum(durations[k] for k in backlog)
        for name, _, ledger in active.values():
            if ledger is extra:
                budget = sum(durations[k] for k in extra[name]["tasks"])
                todo += max(0, budget - (time.time() - extra[name]["started"]) / factor)
        return todo * factor

    def launch_late():
        if strict or not primary_ok or not later or backlog is None:
            return False
        arms = [j["ended"] - j["started"] for j in jobs.values() if j.get("exit") == 0 and j["ended"] - j["started"] > 7200]
        horizon = min(9 * 3600, min(arms) if arms else 5.5 * 3600)
        return remaining() <= horizon

    def event(msg):
        print(time.ctime(), msg, flush=True)

    def submit(card, name, module):
        ledger = jobs if module == "job" else extra
        log = name + ".queue.log" if module == "job" else "extra-" + name + ".log"
        tasks = [name]
        if module == "supplement_runner" and name.startswith("grid_") and not tries.get(name):
            for k in list(backlog):
                if k.startswith("grid_") and not tries.get(k):
                    tasks.append(k)
                    backlog.remove(k)
                    if len(tasks) >= 9:
                        break
        proc = spawn(module, log, card, tasks)
        for k in tasks:
            ledger[k] = dict(card=card, pid=proc.pid, started=time.time(), tasks=tasks, log=log)
        active[card] = (name, proc, ledger)
        event(f"Launched {name} on GPU {card}")

    while True:
        for card, (name, proc, ledger) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            del active[card]
            tasks = ledger[name]["tasks"]
            elapsed = time.time() - ledger[name]["started"]
            if ledger is extra and not code and len(tasks) == 1 and durations[name] > 600:
                scale.append(elapsed / durations[name])
            for k in tasks:
                failed = bool(code and (ledger is jobs or not finished(folder / k)))
                ledger[k].update(exit=code if failed else 0, ended=time.time())
                if failed:
                    if ledger is extra and tries.get(k, 0) < 1:
                        tries[k] = 1
                        backlog.append(k)
                    else:
                        failures.append(k)
            event(f"Finished {tasks} GPU {card}, exit {code}")
            if ledger is jobs and not code:
                event(f"RETURN_TAR returns/{run.name}-{name}.tar.gz")

        health = run / "full" / "health_10k.json"
        if health.is_file() and "health" not in state:
            state["health"] = json.loads(health.read_text(encoding="utf-8"))
            event("Full health 10k " + str(state["health"]))
            archive(
                run,
                "full-health10k",
                [
                    (run / "full" / k, k)
                    for k in ["health_10k.json", "config.json", "initial.json", "runtime.json", "monitor_zero.json"]
                    if (run / "full" / k).is_file()
                ],
            )
        if backlog is None and complete(run, "full"):
            primary, folder = location(run)
            folder.mkdir(parents=True, exist_ok=True)
            backlog = [u for u in units() if not finished(folder / u)]
            backlog.sort(
                key=lambda u: (
                    0 if u == "as_10000" else 1 if u.startswith("as_") or u == "examples" else 2 if not u.startswith("grid_") else 3
                )
            )
            state["cached"] = len(units()) - len(backlog)
            event(f"{len(backlog)} supplemental tasks pending")
        primary_ok = jobs.get("full", {}).get("exit") == 0
        if backlog is not None:
            thresholds = primary_ok or all((primary / (e + "_N10000.done")).exists() for e in ORDER)
            as_ok = (folder / "as_10000" / "unit.done").is_file()

            def ready(k):
                if k.startswith("snr_as_"):
                    return as_ok
                return thresholds or k == "examples" or k.startswith("as_")

        for card in cards:
            if card in active:
                continue
            if pending:
                submit(card, pending.pop(0), "job")
            elif backlog and launch_late():
                event(f"Backfilling while {remaining() / 3600:.2f} GPU hours of inference remain")
                submit(card, later.pop(0), "job")
            elif backlog:
                name = next((k for k in backlog if ready(k)), None)
                if name is not None:
                    backlog.remove(name)
                    submit(card, name, "supplement_runner")
            elif primary_ok and backlog == [] and later:
                submit(card, later.pop(0), "job")
        if primary_ok and backlog == [] and not any(v[2] is extra for v in active.values()) and pack is None:
            pack = spawn("supplement", "supplement.log", "", [])
            event("Packing the Full supplement on CPU")
        if pack is not None and "supplement_exit" not in state and pack.poll() is not None:
            state["supplement_exit"] = pack.poll()
            if not pack.poll():
                event(f"RETURN_TAR returns/{run.name}-supplement.tar.gz")
        state["estimated_remaining_eval_gpu_hours"] = remaining() / 3600 if backlog is not None else None
        state.update(
            supplement_pending=len(backlog or []),
            later=list(later),
            failed=list(failures),
            active={k: v[0] for k, v in active.items()},
            updated=time.time(),
        )
        write(run / "queue_status.json", state)
        if not active:
            break
        time.sleep(3)
    if pack is not None:
        state["supplement_exit"] = pack.wait()
    if all(jobs.get(a, {}).get("exit") == 0 for a in ARMS):
        state["summary_exit"] = spawn("summary", "summary.log", "", []).wait()
        if not state["summary_exit"]:
            event(f"RETURN_TAR returns/{run.name}-summary.tar.gz")
    if failures or backlog or state.get("summary_exit") != 0 or state.get("supplement_exit") != 0:
        raise RuntimeError(
            f"Check queue_status.json and logs. Failed: {failures}, blocked: {backlog}. Rerun to resume."
        )


def main(run):
    cards = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    children = []
    state = dict(status="preflight", started=time.time(), cards=cards)

    def spawn(module, log, card, args):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=card)
        if module in ("supplement_runner", "supplement", "preflight"):
            env.update(PYTHONPATH=str((run / "quality_deps").resolve()) + os.pathsep + env["PYTHONPATH"])
        with (run / log).open("a", encoding="utf-8") as f:
            p = subprocess.Popen(
                [sys.executable, "-u", "-m", "xattnmark." + module, str(run), *args],
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(9,),
            )
        children.append(p)
        return p

    def stop(*_args):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, stop)
    try:
        write(run / "queue_status.json", state)
        check(run, cards)
        if spawn("preflight", "preflight.log", cards[0], []).wait():
            raise RuntimeError("Hardware preflight failed. See preflight.log")
        print("Preflight passed", flush=True)
        state["status"] = "running"
        schedule(run, cards, state, spawn)
        state["status"] = "ok"
    except BaseException:
        state.update(status="failed", error=traceback.format_exc())
        write(run / "queue_status.json", state)
        try:
            archive(
                run,
                "controller-failed-" + str(time.time_ns()),
                [(f, f.name) for f in run.iterdir() if f.suffix in (".log", ".json")],
            )
        except Exception:
            traceback.print_exc()
        raise
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for p in children:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                p.wait()
        state["ended"] = time.time()
        write(run / "queue_status.json", state)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
