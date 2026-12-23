#!/usr/bin/env bash
# Download speechbrain/spkrec-ecapa-voxceleb from hf-mirror (huggingface.co is unreachable here).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${1:-$PROJECT_ROOT/work/experiments/models/ecapa-voxceleb}"
MIRROR="${HF_MIRROR:-https://hf-mirror.com}"
REPO="speechbrain/spkrec-ecapa-voxceleb"

mkdir -p "$DEST"
for f in hyperparams.yaml classifier.ckpt label_encoder.txt mean_var_norm_emb.ckpt \
         embedding_model.ckpt config.json; do
    if [[ ! -s "$DEST/$f" ]]; then
        curl -sL --fail --retry 5 -o "$DEST/$f" "$MIRROR/$REPO/resolve/main/$f"
    fi
done

expected_embed=0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2
actual_embed=$(sha256sum "$DEST/embedding_model.ckpt" | cut -d' ' -f1)
echo "embedding_model sha256=$actual_embed"
[[ "$actual_embed" == "$expected_embed" ]]
echo "ECAPA-VoxCeleb OK -> $DEST"
