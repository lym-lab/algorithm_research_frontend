#!/usr/bin/env bash
# 串行编排（第二段）：等 B 分片（pid 46173）跑完，再跑 A 剩下的 46 条（skip 4）。
# 背景：A 在 18:54 启动、只完成 4 条就被 OOM 杀掉（B 在 18:57 起、19:04 也被杀）。
# 现在改成严格串行 + 8 GB swap，避免两个进程同时占 7–8 GB 再被内核杀。
set -uo pipefail
cd /opt/e2e-repro
PID_B=${1:-0}
if [ "$PID_B" != "0" ]; then
  echo "[orch2] waiting for pid $PID_B ... $(date)"
  while kill -0 "$PID_B" 2>/dev/null; do sleep 120; done
  echo "[orch2] pid $PID_B finished at $(date)"
fi
echo "[orch2] starting shard A2 (skip 4, limit 46) at $(date)"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 E2E_WHISPER=medium OMP_NUM_THREADS=8 \
  /opt/e2e-venv/bin/python tools/evaluate.py \
  --exp paper_table --manifest libritts_train100_80_20_test \
  --skip 4 --limit 46 --epochs 500 --device cpu --tag srv100_a2 \
  >> results/srv100_a2.log 2>&1
echo "[orch2] shard A2 done at $(date)"
