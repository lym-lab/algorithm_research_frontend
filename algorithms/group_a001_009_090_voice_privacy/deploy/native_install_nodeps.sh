#!/usr/bin/env bash
# 逐包安装（--no-deps）：绕开 pip 解析器去 PyPI 拉元数据的慢路径。
# 适用：云主机到 pypi 的 CDN 不稳、解析阶段频繁超时的情况。
# 用法：sudo bash deploy/native_install_nodeps.sh
set -uo pipefail
cd "$(dirname "$0")/.."

export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_DEFAULT_TIMEOUT=120
export PIP_RETRIES=10
PIP="python3 -m pip install --no-cache-dir --no-deps --retries 10 --timeout 120"

echo "==> 0 系统依赖"
apt-get install -y -qq python3-pip ffmpeg libsndfile1 libgomp1 >/dev/null 2>&1 || true

echo "==> 1 pip 工具链"
$PIP "setuptools==75.6.0" wheel pip

echo "==> 2 torch CPU（torch 官方 CPU 索引，直连快）"
python3 -m pip install --no-cache-dir --no-deps --retries 10 --timeout 120 \
  "torch==2.3.0+cpu" "torchaudio==2.3.0+cpu" "torchvision==0.18.0+cpu" \
  --extra-index-url https://download.pytorch.org/whl/cpu

echo "==> 3 其余依赖（逐个装，失败不中断，最后汇总）"
FAILED=""
while IFS= read -r line; do
  case "$line" in ''|'#'*) continue;; esac
  if ! $PIP "$line" >/tmp/pip_one.log 2>&1; then
    FAILED="$FAILED $line"
    echo "   FAIL $line"
  else
    echo "   ok   $line"
  fi
done < <(grep -vE '^(mkl|intel-openmp|openai-whisper)==' requirements/core.txt)

echo "==> 4 openai-whisper（sdist，无隔离构建）"
python3 -m pip install --no-cache-dir --no-deps --no-build-isolation --retries 10 --timeout 120 \
  "openai-whisper==20231117" || FAILED="$FAILED openai-whisper"

echo "==> 5 自检"
python3 - <<'PY'
import importlib
mods = ["torch","torchaudio","numpy","scipy","librosa","soundfile","transformers",
        "onnx","onnxruntime","onnx2torch","speechbrain","fastapi","uvicorn","whisper"]
for m in mods:
    try:
        importlib.import_module(m); print("ok", m)
    except Exception as e:
        print("MISS", m, type(e).__name__, e)
PY
echo "FAILED_PKGS:$FAILED"
