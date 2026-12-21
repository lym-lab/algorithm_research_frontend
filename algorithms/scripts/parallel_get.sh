#!/usr/bin/env bash
# 并行分段下载大文件。
# 背景：本机通过代理访问 pytorch.org 只有约 68 KB/s，阿里云镜像单连接也只有约 230 KB/s，
# 但限速是按连接算的，所以开多个连接分段下载可以显著提速。
#
# 用法： bash parallel_get.sh <URL> <输出文件> [并发数=8]
set -u

URL="$1"
OUT="$2"
N="${3:-8}"
WORK="$(dirname "$OUT")/.parts_$(basename "$OUT")"
mkdir -p "$WORK"

TOTAL=$(curl -sIL --max-time 30 "$URL" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}' | tail -1)
if [ -z "$TOTAL" ] || [ "$TOTAL" -lt 1 ] 2>/dev/null; then
  echo "取不到文件大小：$URL" >&2
  exit 1
fi
echo "文件大小：$(( TOTAL / 1024 / 1024 )) MB，并发 $N"

CHUNK=$(( (TOTAL + N - 1) / N ))
pids=""
for i in $(seq 0 $((N - 1))); do
  START=$(( i * CHUNK ))
  END=$(( START + CHUNK - 1 ))
  [ "$END" -ge "$TOTAL" ] && END=$(( TOTAL - 1 ))
  [ "$START" -ge "$TOTAL" ] && break
  # --retry 应对代理偶发的连接中断；-C - 断点续传由外层重跑保证
  curl -sL --retry 5 --retry-delay 3 --retry-all-errors --max-time 3600 \
       -r "${START}-${END}" -o "$WORK/part_$(printf %03d "$i")" "$URL" &
  pids="$pids $!"
done
wait $pids

# 校验每段大小，缺哪段补哪段
FAIL=0
for i in $(seq 0 $((N - 1))); do
  f="$WORK/part_$(printf %03d "$i")"
  [ -f "$f" ] || { echo "缺少分段 $i"; FAIL=1; continue; }
  START=$(( i * CHUNK )); END=$(( START + CHUNK - 1 ))
  [ "$END" -ge "$TOTAL" ] && END=$(( TOTAL - 1 ))
  WANT=$(( END - START + 1 ))
  GOT=$(stat -c %s "$f")
  if [ "$GOT" -ne "$WANT" ]; then
    echo "分段 $i 大小不符：$GOT != $WANT，重下"
    curl -sL --retry 5 --retry-delay 3 --retry-all-errors --max-time 3600 \
         -r "${START}-${END}" -o "$f" "$URL"
    GOT=$(stat -c %s "$f")
    [ "$GOT" -ne "$WANT" ] && { echo "分段 $i 仍然失败"; FAIL=1; }
  fi
done

if [ "$FAIL" -ne 0 ]; then
  echo "有分段下载失败，保留 $WORK 便于重跑" >&2
  exit 1
fi

cat "$WORK"/part_* > "$OUT"
GOT=$(stat -c %s "$OUT")
if [ "$GOT" -ne "$TOTAL" ]; then
  echo "合并后大小不符：$GOT != $TOTAL" >&2
  exit 1
fi
rm -rf "$WORK"
echo "完成：$OUT ($(( GOT / 1024 / 1024 )) MB)"
