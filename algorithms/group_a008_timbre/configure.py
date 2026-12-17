"""Run from the overlay root with the official repository path and checkpoint filename."""
import argparse
from pathlib import Path
import yaml
p = argparse.ArgumentParser()
p.add_argument("repo", type=Path)
p.add_argument("checkpoint", help="filename under watermarking_model/results/ckpt/pth")
a = p.parse_args()
root = a.repo.resolve() / "watermarking_model"
if Path(a.checkpoint).name != a.checkpoint:
    raise SystemExit("checkpoint must be a filename")
if not (root / "results/ckpt/pth" / a.checkpoint).is_file():
    raise SystemExit("checkpoint not found in results/ckpt/pth")
cfg = root / "config"
model = yaml.safe_load((cfg / "model.yaml").read_text())
model["test"]["model_name"] = a.checkpoint
for name, content in [("model.local.yaml", yaml.safe_dump(model, allow_unicode=True, sort_keys=False)), ("train.local.yaml", (cfg / "train.yaml").read_text())]:
    dest = cfg / name
    if dest.exists():
        print("保留已有配置", dest)
    else:
        dest.write_text(content)
        print("已创建", dest)
f = root / "distortions/mel_transform.py"
s = f.read_text()
old = "from frequency import window_sumsquare"
if old in s:
    f.write_text(s.replace(old, "from distortions.frequency import window_sumsquare"))
    print("已修正导入", f)
