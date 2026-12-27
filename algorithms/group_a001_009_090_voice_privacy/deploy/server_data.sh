#!/usr/bin/env bash
# 按论文口径拉全 a001 需要的数据集（Linux 服务器侧）：
#   LibriTTS train-clean-100 / test-clean / dev-clean、CMU ARCTIC 6 说话人、THCHS30
#   + Whisper medium（论文 WER 用的就是 medium）
# 用法：bash /opt/e2e-repro/deploy/server_data.sh
set -uo pipefail
ROOT=/opt/e2e-repro
cd "$ROOT"

# 选一个带 requests 的解释器：venv 优先，没有就退回系统 python3
PY=/opt/e2e-venv/bin/python
$PY -c 'import requests' 2>/dev/null || PY=python3
echo "using python: $PY"

echo "[1/4] LibriTTS（train-clean-100 + test-clean + dev-clean，约 10.2 GB）"
$PY tools/download_data.py --only libritts_train100,libritts_test,libritts_dev 2>&1 | tail -3

echo "[2/4] THCHS30（6.45 GB）"
$PY tools/download_data.py --only thchs30 2>&1 | tail -3

echo "[3/4] CMU ARCTIC 6 说话人（约 0.5 GB）"
$PY tools/fetch_arctic.py 2>&1 | tail -3

echo "[4/4] Whisper medium（论文 WER 口径，1.5 GB）"
$PY tools/download_data.py --only whisper_medium 2>&1 | tail -2

echo "[extract] 解包并删除压缩包"
mkdir -p data/src
for f in data/src/libritts_train_clean_100.tar.gz data/src/libritts_test_clean.tar.gz \
         data/src/libritts_dev_clean.tar.gz data/src/data_thchs30.tgz; do
  if [ -f "$f" ]; then
    echo "  tar -xf $f"
    tar -xf "$f" -C data/src && rm -f "$f"
  fi
done
echo "[done] 数据目录："
du -sh data/src/* 2>/dev/null | head -10
df -h / | tail -1
echo DATA_DONE
