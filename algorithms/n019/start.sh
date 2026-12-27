#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${N019_ASSETS:?Set N019_ASSETS to the absolute assets directory}"
export PYTHONPATH="$PWD/src:$PWD/service"
: "${N019_DU_ASSETS:?Set N019_DU_ASSETS to the model directory}"
export N019_DEVICE=cpu N019_BIND_HOST=127.0.0.1 N019_BIND_PORT=8178
export N019_PUBLIC_BASE_URL="${N019_PUBLIC_BASE_URL:-http://127.0.0.1:$N019_BIND_PORT}"
export N019_RESULTS_DIR="${N019_RESULTS_DIR:-$HOME/.local/share/n019/results}"
export N019_HUBERT_MODEL="$N019_ASSETS/hubert"
export N019_HUBERT_SHA256=062249fffb353eab67547a2fbc129f7c31a2f459faf641b19e8fb007cc5c48ad
export N019_CODEBOOK="$N019_ASSETS/kmeans_k200.npz"
export N019_VOCODER="$N019_DU_ASSETS/nt_vocoder.pt"
export N019_TARGET_BANK="$N019_DU_ASSETS/nt_target_bank.npz"
export HF_HUB_OFFLINE=1
exec python -m n019_service
