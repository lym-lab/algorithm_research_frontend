#!/usr/bin/env bash
set -u
OUT="${1:?usage: monitor_resources.sh OUTPUT_CSV}"
PATTERN="inference_v2.py"
START=$(date +%s)
printf 'unix_time,total_mb,used_mb,free_mb,available_mb,buffcache_mb,rss_mb\n' > "$OUT"
while true; do
  TS=$(date +%s)
  MEM=$(free -m | awk '/Mem:/{print $2","$3","$4","$7","$6}')
  PIDS=$(pgrep -f "$PATTERN" || true)
  RSS_KB=0
  for P in $PIDS; do
    R=$(ps -o rss= -p "$P" 2>/dev/null | tr -d ' ')
    [ -n "$R" ] && RSS_KB=$R
  done
  RSS_MB=$((RSS_KB / 1024))
  printf '%s,%s,%s\n' "$TS" "$MEM" "$RSS_MB" >> "$OUT"
  if [ -z "$PIDS" ] && [ $((TS - START)) -gt 30 ]; then
    break
  fi
  sleep 3
done
