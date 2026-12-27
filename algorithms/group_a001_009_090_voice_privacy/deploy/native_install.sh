#!/usr/bin/env bash
# 原生（非 Docker）安装：CPU 版依赖。用于没有 GPU、或 Docker 网络不好时的兜底部署。
# 用法：sudo bash deploy/native_install.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_DEFAULT_TIMEOUT=120
export PIP_RETRIES=8
export DEBIAN_FRONTEND=noninteractive

echo "==> 0/4 系统依赖"
apt-get update -qq
apt-get install -y -qq python3-pip ffmpeg libsndfile1 libgomp1 >/dev/null

echo "==> 1/4 pip 基础"
python3 -m pip install --no-cache-dir "setuptools==75.6.0" wheel

echo "==> 2/4 torch CPU（约 190 MB）"
python3 -m pip install --no-cache-dir \
  "torch==2.3.0+cpu" "torchaudio==2.3.0+cpu" "torchvision==0.18.0+cpu" \
  --extra-index-url https://download.pytorch.org/whl/cpu

echo "==> 3/4 其余依赖"
grep -vE '^(mkl|intel-openmp)==' requirements/core.txt > /tmp/core.txt
python3 -m pip install --no-cache-dir --no-build-isolation -r /tmp/core.txt

echo "==> 4/4 自检"
python3 - <<'PY'
import torch, torchaudio, transformers, librosa, soundfile, whisper, onnx2torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("torchaudio", torchaudio.__version__, "transformers", transformers.__version__)
PY
echo "INSTALL_OK"
