#!/bin/bash
# 等待:消融队列结束 + AntiFake 运行结束且产出保护音频 → 跑信道失效评测(加分项)
cd /home/study/orpheus
n=0
while [ $n -lt 90 ]; do
  if ! pgrep -f "jobs_ablatio[n]" >/dev/null \
     && ! pgrep -f "run_ours.p[y]" >/dev/null \
     && [ -f /tmp/af_protected.wav ]; then
    break
  fi
  sleep 120; n=$((n+1))
done
if [ -f /tmp/af_protected.wav ]; then
  echo "[$(date)] AntiFake 完成,启动信道评测"
  ./venv/bin/python scripts/run_channel_eval.py --tag r12final
else
  echo "[$(date)] 等待超时或AntiFake失败,不跑信道评测"
fi
