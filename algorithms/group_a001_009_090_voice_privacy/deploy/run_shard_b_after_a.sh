#!/usr/bin/env bash
# a001 100 条样本的串行编排：A 分片（1-50）跑完后自动启动 B 分片（51-100）。
# 为什么要串行：两个进程同时跑会 OOM（实测 B 被内核杀：anon-rss 8.27 GB + A 的 ~7 GB > 15 GB）。
set -uo pipefail
cd /opt/e2e-repro
PID_A=${1:-0}
if [ "$PID_A" != "0" ]; then
  echo "[orch] waiting for pid $PID_A ..."
  while kill -0 "$PID_A" 2>/dev/null; do sleep 120; done
  echo "[orch] pid $PID_A finished at $(date)"
fi
echo "[orch] starting shard B at $(date)"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 E2E_WHISPER=medium OMP_NUM_THREADS=8 \
  /opt/e2e-venv/bin/python tools/evaluate.py \
  --exp paper_table --manifest libritts_train100_80_20_test \
  --skip 50 --limit 50 --epochs 500 --device cpu --tag srv100_b \
  >> results/srv100_b.log 2>&1
echo "[orch] shard B done at $(date)"
