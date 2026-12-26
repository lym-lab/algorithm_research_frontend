"""Local integration test using random weights inside a temporary directory."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from unittest.mock import patch

import numpy as np
import torch

project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project))

from xattnmark import common, evaluate, export, model, supplement_runner, train, training

torch.set_num_threads(2)

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    shutil.copytree(
        project / "xattnmark",
        td / "xattnmark",
        ignore=shutil.ignore_patterns("*.pth", "*.zip", "__pycache__"),
    )
    shutil.copytree(project / "configs", td / "configs")
    shutil.copy2(project / "validation_index.json", td / "validation_index.json")
    (td / "SHA256SUMS").write_text("fixture", encoding="utf-8")

    old_cwd = Path.cwd()
    os.chdir(td)
    try:
        arm = "no_crossattn"
        run = Path("runs/test")
        branch = run / arm
        branch.mkdir(parents=True)
        cfg = train.config(run, arm)
        m = model.XAttnMark(model.ModelConfig.from_dict(cfg.model))
        torch.save(
            dict(
                step=73000,
                config=cfg.to_dict(),
                ema=m.state_dict(),
                config_hash=training._config_hash(cfg),
            ),
            branch / "checkpoint_last.pt",
        )
        common.write(branch / "config.json", cfg.to_dict())
        common.write(branch / "complete.json", dict(step=73000))
        export.export(run, arm)
        with tarfile.open("returns/test-no_crossattn-ema.tar.gz") as z:
            z.extractall(td / "fresh")
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import torch, infer; m = infer.load(); "
                "x = torch.zeros(1, 1, 16000); y, _ = m.watermark(x, torch.zeros(1, 16)); "
                "assert m.detector(y)['msg_logits'].shape == (1, 16)",
            ],
            cwd=td / "fresh/report",
            env=dict(os.environ, PYTHONPATH=""),
            check=True,
        )

        adapter = evaluate.XAttnMarkAdapter(m, "cpu")
        test = np.load(project / "paper_eval/test_5s.npy")[:2, :16000]
        np.save("tiny.npy", test)
        np.save("calib.npy", np.tile(test, (225, 1)))
        pool = np.arange(100, dtype=np.uint16)
        ids = np.array([0, 1])
        base = td / "base"
        base.mkdir()
        with (
            patch.object(evaluate, "TEST", Path("tiny.npy")),
            patch.object(evaluate, "VAL", Path("calib.npy")),
            patch.object(supplement_runner, "pairs", return_value=(pool, ids, ids)),
        ):
            cache = {}
            for edit, i in [("speed", 0), ("pink_noise", 3), ("aac", 4), ("mp3", 0)]:
                common.write(base / (edit + "_N10000.json"), dict(threshold=0.5))
                folder = td / edit
                folder.mkdir()
                with torch.no_grad():
                    supplement_runner.sweep(folder, base, f"grid_{edit}_{i}", adapter, cache)
                assert common.valid(folder, edit)
                if edit == "pink_noise":
                    fresh = td / "without_cache"
                    fresh.mkdir()
                    with torch.no_grad():
                        supplement_runner.sweep(fresh, base, "grid_pink_noise_3", adapter)
                    assert (fresh / (edit + ".done")).read_bytes() == (folder / (edit + ".done")).read_bytes()
    finally:
        os.chdir(old_cwd)

print("EMA export, standalone inference, and supplement grids OK")
