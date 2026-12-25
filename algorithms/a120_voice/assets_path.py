"""Use either the portable model pack or a previous A120 experiment tree."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = json.loads((HERE / "checksums.json").read_text(encoding="utf-8"))


def paths(model):
    if "A120_ROOT" not in os.environ:
        return {name: HERE / "assets" / name for name in FILES[model]}
    root = Path(os.environ["A120_ROOT"]).resolve()
    exp = root / "experiments/a120"
    mapping = {}
    for name in FILES[model]:
        prefix, filename = name.split("/", 1)
        if filename == "speaker_space.npz":
            choices = {"facodec": ["facodec_ks110", "facodec_pilot_v1", "facodec_multik_v1"],
                       "diffhiervc": ["diffhiervc_multik_v1", "diffhiervc_multik_t4", "diffhiervc_pilot_v2"]}
            options = [exp / "results" / run / filename for run in choices[model]]
            path = next((p for p in options if p.is_file() and digest(p) == FILES[model][name]), options[0])
        elif prefix in ("Diff-HierVC", "facodec_space"):
            path = exp / "vendor" / name
        else:
            path = (root if prefix == "facodec" else exp) / "models" / name
        if not path.resolve().is_relative_to(root):
            raise RuntimeError("模型文件超出项目目录。")
        mapping[name] = path
    return mapping


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify(model):
    mapping = paths(model)
    for name, path in mapping.items():
        if not path.is_file():
            raise FileNotFoundError(f"缺少 {name}，请按 README 放好 {model} 模型包。")
        if digest(path) != FILES[model][name]:
            raise RuntimeError(f"{name} 校验未通过，请核对模型包版本。")
    return mapping


if __name__ == "__main__":
    for key in FILES:
        print(key, len(verify(key)), "files OK")
