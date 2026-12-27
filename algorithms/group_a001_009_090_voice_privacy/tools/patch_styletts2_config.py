"""把 HF 下载的 StyleTTS2 config.yml 改成仓库内相对路径（等价于上游 download_models.py 的收尾步骤）。

上游 `download_models.py:49-58` 做的事：把 ASR/F0/PLBERT 路径指向 vendored 的
`tts_models/styletts2/Utils/*`，否则 build_model 找不到这三个辅助模型。
"""
from __future__ import annotations

import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "checkpoints", "StyleTTS2", "base_models", "config.yml")

PATCH = {
    "ASR_config": "tts_models/styletts2/Utils/ASR/config.yml",
    "ASR_path": "tts_models/styletts2/Utils/ASR/epoch_00080.pth",
    "F0_path": "tts_models/styletts2/Utils/JDC/bst.t7",
    "PLBERT_dir": "tts_models/styletts2/Utils/PLBERT",
}


def main() -> int:
    if not os.path.exists(CFG):
        print(f"missing {CFG}")
        return 1
    with open(CFG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    changed = {k: (cfg.get(k), v) for k, v in PATCH.items() if cfg.get(k) != v}
    cfg.update(PATCH)
    with open(CFG, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
    for k, (old, new) in changed.items():
        print(f"{k}: {old} -> {new}")
    print(f"patched {CFG}")

    # 补丁改了文件内容 → 同步更新 weights/manifest.json 里的 sha256，否则 check_weights 会报 SHA-BAD
    import hashlib
    import json

    manifest_path = os.path.join(ROOT, "weights", "manifest.json")
    rel = os.path.relpath(CFG, ROOT).replace("\\", "/")
    if os.path.exists(manifest_path):
        manifest = json.load(open(manifest_path, encoding="utf-8"))
        if rel in manifest:
            h = hashlib.sha256(open(CFG, "rb").read()).hexdigest()
            if manifest[rel]["sha256"] != h:
                manifest[rel]["sha256"] = h
                manifest[rel]["patched"] = "ASR/F0/PLBERT 路径改写为仓库内相对路径"
                json.dump(dict(sorted(manifest.items())), open(manifest_path, "w", encoding="utf-8"),
                          indent=2, ensure_ascii=False)
                print(f"manifest sha256 updated for {rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
