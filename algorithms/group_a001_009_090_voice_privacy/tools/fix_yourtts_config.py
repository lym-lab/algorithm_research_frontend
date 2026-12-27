"""修复 YourTTS 加载：给缓存里的 config.json 补上 `language_ids_file`。

根因（a009 的 6 个 TTS 里最后一个卡点）：
    Coqui 的 Vits 只有在 `config.language_ids_file` 非空时才会建 `LanguageManager`；
    否则 `num_languages = 0`，`emb_l` 变成 [0,4]，而 YourTTS checkpoint 里是 [3,4]
    → `size mismatch for emb_l.weight`，三个 TTS 版本（0.12/0.14/0.22）全部失败。

修法：把 zip 里自带的 `language_ids.json`（en/fr/pt 三种语言）写进 config。
可重复执行，幂等。

用法：
    python tools/fix_yourtts_config.py [--cache /opt/e2e-repro/.cache/tts_models/tts]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "tts_models--multilingual--multi-dataset--your_tts"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, ".cache", "tts_models", "tts"))
    args = ap.parse_args()

    base = os.path.join(args.cache, NAME)
    cfg_path = os.path.join(base, "config.json")
    ids_path = os.path.join(base, "language_ids.json")
    if not os.path.exists(cfg_path):
        print(f"找不到 {cfg_path}（先把 your_tts 权重放到 TTS 缓存）")
        return 1
    if not os.path.exists(ids_path):
        print(f"找不到 {ids_path}")
        return 1

    cfg = json.load(open(cfg_path, encoding="utf-8"))
    cfg["language_ids_file"] = ids_path
    cfg["use_language_embedding"] = True
    json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("patched:", cfg_path)
    print("  language_ids_file =", ids_path)
    print("  languages =", open(ids_path, encoding="utf-8").read().strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
