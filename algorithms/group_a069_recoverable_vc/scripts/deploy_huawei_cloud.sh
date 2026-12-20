#!/usr/bin/env bash
# One-click deployment script for Huawei Cloud Ubuntu 22.04 ECS (GPU T4 or CPU)
# Usage:
#   chmod +x scripts/deploy_huawei_cloud.sh
#   ./scripts/deploy_huawei_cloud.sh
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

echo "=== [1/5] Checking hardware ==="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total --format=csv
    HAS_GPU=1
else
    echo "No NVIDIA GPU detected, using CPU mode."
    HAS_GPU=0
fi

echo "=== [2/5] Installing system dependencies (ffmpeg, libsndfile1, python3-venv) ==="
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip ffmpeg libsndfile1

echo "=== [3/5] Creating virtual environment ==="
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "=== [4/5] Installing PyTorch & project dependencies ==="
if [ "$HAS_GPU" -eq 1 ]; then
    pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
else
    pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
fi
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    "numpy<2.0" scipy librosa soundfile pyyaml tqdm pystoi pydub \
    matplotlib scikit-learn fastapi uvicorn python-multipart requests huggingface_hub
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple pesq || echo "Warning: pesq build failed, continuing without PESQ"

echo "=== [5/5] Verifying checkpoints ==="
export CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$PROJECT_DIR/checkpoints}"
for f in \
    "$CHECKPOINT_ROOT/adain_vc/model.ckpt" \
    "$CHECKPOINT_ROOT/adain_vc/config.yaml" \
    "$CHECKPOINT_ROOT/adain_vc/attr.pkl" \
    "$CHECKPOINT_ROOT/dvector/dvector-step250000.pt" \
    "$CHECKPOINT_ROOT/dvector/log_melspectrogram.pt"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: Missing checkpoint file: $f"
        echo "Please upload checkpoints to $CHECKPOINT_ROOT before starting the API."
        exit 1
    fi
done

echo "All checkpoints verified! Starting FastAPI service on 0.0.0.0:8000 ..."
nohup python scripts/run_api.py --host 0.0.0.0 --port 8000 > server.log 2>&1 &
sleep 3
curl -s http://127.0.0.1:8000/health || true
echo ""
echo "Deployment complete. Tail logs via: tail -f $PROJECT_DIR/server.log"
