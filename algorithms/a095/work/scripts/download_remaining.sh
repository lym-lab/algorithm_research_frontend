#!/usr/bin/env bash
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A095_ROOT="$(cd "$HERE/../.." && pwd)"
cd "$A095_ROOT/voice-anon-simple/Projected CFG Anonymization"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1
export PATH="$A095_ROOT/.venv/bin:$PATH"
export PYTHONUNBUFFERED=1

python3 - <<'PY'
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download

items = [
    ("Plachta/ASTRAL-quantization", "bsq2048/bsq2048_light.pth", "pretrained/astral/bsq2048/bsq2048_light.pth"),
    ("funasr/campplus", "campplus_cn_common.bin", "pretrained/campplus/campplus_cn_common.bin"),
    ("nvidia/bigvgan_v2_22khz_80band_256x", "config.json", None),
    ("nvidia/bigvgan_v2_22khz_80band_256x", "bigvgan_generator.pt", None),
    ("facebook/hubert-large-ll60k", "pytorch_model.bin", None),
]
for repo, fn, dst in items:
    print(f"START {repo}/{fn}", flush=True)
    p = hf_hub_download(repo_id=repo, filename=fn)
    if dst:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        print(f"SAVED {dst}", flush=True)
    else:
        print(f"DONE {p}", flush=True)
print("ALL_DONE", flush=True)
PY
echo "EXIT=$?"
