"""Export independently loadable CPU EMA inference archives (without optimizer state)."""
import json
import os
from pathlib import Path
import sys

import torch

from .common import archive, digest, write
from .model import ModelConfig, XAttnMark
from .train import config
from .training import _config_hash


def export(run, arm):
    run = Path(run)
    path = run / arm / "checkpoint_last.pt"
    meta = json.loads((run / arm / "complete.json").read_text(encoding="utf-8"))
    expected = config(run, arm)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if (
        meta["step"] != 73000
        or ck["step"] != 73000
        or ck["config"] != expected.to_dict()
        or ck["config_hash"] != _config_hash(expected)
    ):
        raise ValueError(path)
    model = XAttnMark(ModelConfig.from_dict(expected.model))
    model.load_state_dict(ck["ema"], strict=True)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError(path)
    folder = run / "ema" / arm
    folder.mkdir(exist_ok=True, parents=True)
    tmp = folder / "ema.tmp"
    dest = folder / "ema.pt"
    torch.save(model.state_dict(), tmp)
    model.load_state_dict(torch.load(tmp, map_location="cpu", weights_only=True), strict=True)
    os.replace(tmp, dest)
    info = folder / "model.json"
    write(
        info,
        dict(
            step=73000,
            arm=arm,
            model=expected.model,
            ema_sha256=digest(dest),
            source_sha256=digest(path),
        ),
    )
    files = [
        (dest, "ema.pt"),
        (info, "model.json"),
        (Path("xattnmark/model.py"), "model.py"),
        (Path("xattnmark/infer.py"), "infer.py"),
        (run / arm / "config.json", "training_config.json"),
    ]
    vendor = Path("xattnmark/vendor")
    for p in sorted(vendor.iterdir()):
        if p.is_file() and (p.suffix == ".py" or p.name == "LICENSE"):
            files.append((p, "vendor/" + p.name))
    final = archive(run, arm + "-ema", files)
    write(folder / "export.json", dict(sha256=digest(final), checkpoint_sha256=digest(path)))


if __name__ == "__main__":
    export(Path(sys.argv[1]), sys.argv[2])
