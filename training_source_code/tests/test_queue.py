"""Replay historical GPU times with simulated processes. Nothing is trained."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xattnmark import controller as c
from xattnmark import supplement_plan as plan
from xattnmark.common import ARMS, ORDER

times = json.loads((Path(__file__).resolve().parents[1] / "xattnmark/assets/durations.json").read_text(encoding="utf-8"))


def case(root, strict=False, cached=0, fail=False, slower=1.0):
    base = root / "primary"
    folder = root / "extra"
    base.mkdir()
    folder.mkdir()
    scenarios = {
        "full": 6.383,
        "no_temporal": 5.673,
        "no_gamma": 5.513,
        "no_tf": 5.665,
        "no_crossattn": 5.65,
    }
    done = set(plan.units()[:cached])

    def mark(k):
        done.add(k)
        if k == "full":
            for e in ORDER:
                (base / (e + "_N10000.done")).touch()
        if k == "as_10000":
            (folder / k).mkdir(exist_ok=True)
            (folder / k / "unit.done").touch()

    if "as_10000" in done:
        mark("as_10000")
    launches = []
    busy = {}
    state = {}
    now = 0
    failed = False

    class Proc:
        pid = 9

        def __init__(self, card, tasks, t):
            self.card = card
            self.tasks = tasks
            self.t = t
            self.returncode = None

        def poll(self):
            nonlocal failed
            if self.returncode is not None:
                return self.returncode
            if now < self.t:
                return None
            if self.card:
                busy.pop(self.card)
            self.returncode = 0
            for k in self.tasks:
                if fail and not failed and k.startswith("grid_"):
                    self.returncode = 1
                    failed = True
                    break
                mark(k)
            return self.returncode

        def wait(self):
            nonlocal now
            now = max(now, self.t)
            return self.poll()

    def spawn(module, _log, card, args):
        tasks = args or [module]
        assert card not in busy
        if card:
            busy[card] = tasks
        if tasks[0].startswith("snr_as_"):
            assert "as_10000" in done
        if tasks[0] in ("no_tf", "no_crossattn"):
            assert "full" in done
            if strict and not fail:
                assert set(plan.units()) <= done.union(*(set(v) for v in busy.values()))
        if module == "supplement_runner":
            assert "full" in done
        launches.extend((k, now) for k in tasks)
        if module == "job":
            dt = scenarios[tasks[0]] * 3600
        elif module == "supplement_runner":
            dt = sum(times[k] * slower for k in tasks)
        else:
            dt = 0
        return Proc(card, tasks, now + dt)

    def sleep(t):
        nonlocal now
        now += t

    with (
        patch.object(c, "write", lambda *a: None),
        patch.object(c.time, "time", lambda: now),
        patch.object(c.time, "sleep", sleep),
        patch.object(c, "complete", lambda *a: "full" in done),
        patch.object(plan, "location", lambda _run: (base, folder)),
        patch.object(plan, "finished", lambda p: p.name in done),
        patch.dict(os.environ, STRICT_INFERENCE_FIRST=str(int(strict))),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        c.schedule(root, ["0", "1", "2"], state, spawn)
    assert set(ARMS).union(plan.units()) <= done and not busy
    assert len({k for k, _ in launches}) == 144 - cached
    assert state["summary_exit"] == state["supplement_exit"] == 0 and not state["failed"]
    print(
        f"strict={strict} cached={cached} retry={fail} eval_scale={slower} "
        f"total={now / 3600:.2f}h supplement={dict(launches)['supplement'] / 3600:.2f}h"
    )


if __name__ == "__main__":
    for args in [(True, 0), (False, 0), (False, 63), (False, 137), (False, 0, True), (True, 0, False, 1.3), (False, 0, False, 1.3)]:
        with tempfile.TemporaryDirectory() as d:
            case(Path(d), *args)
