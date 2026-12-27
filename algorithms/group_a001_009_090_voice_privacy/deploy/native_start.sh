#!/usr/bin/env bash
# 原生启动（CPU 机型兜底方案，不依赖 Docker）
# 用法：bash deploy/native_start.sh [端口]
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${1:-8000}"

export E2E_DEVICE="${E2E_DEVICE:-cpu}"
export E2E_CHUNK_SECONDS="${E2E_CHUNK_SECONDS:-8}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$PWD/checkpoints/hf}"
export TQDM_DISABLE=1

mkdir -p results/web
pkill -f 'uvicorn app.backend.main' 2>/dev/null || true
sleep 1
nohup python3 -m uvicorn app.backend.main:app --host 0.0.0.0 --port "$PORT" \
  > /root/app.log 2>&1 &
echo "started pid=$! port=$PORT log=/root/app.log"
sleep 5
tail -3 /root/app.log || true
