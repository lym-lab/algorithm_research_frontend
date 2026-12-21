#!/bin/bash
# 串行任务队列:GPU 任务逐个执行,避免显存争抢。
# 用法: nohup ./scripts/queue_run.sh jobs.txt > logs/queue.log 2>&1 &
# jobs.txt 每行一条完整命令(建议绝对路径),# 开头为注释。
QUEUE_FILE=${1:?用法: queue_run.sh <jobs.txt>}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_ETAG_TIMEOUT=${HF_HUB_ETAG_TIMEOUT:-3}
n=0
while IFS= read -r cmd; do
  case "$cmd" in ''|\#*) continue;; esac
  n=$((n+1))
  echo "[queue $(date +%H:%M:%S)] job#$n START: $cmd"
  bash -c "$cmd"
  rc=$?
  echo "[queue $(date +%H:%M:%S)] job#$n EXIT=$rc"
done < "$QUEUE_FILE"
echo "[queue $(date +%H:%M:%S)] ALL DONE ($n jobs)"
