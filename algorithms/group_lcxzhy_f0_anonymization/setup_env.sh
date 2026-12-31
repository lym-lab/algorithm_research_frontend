#!/usr/bin/env bash
# 在 Linux 服务器上为「论文讲解_推理样例」配置 Python 环境并安装依赖。
# 用法:
#   bash setup_env.sh          只建环境、装依赖、自检
#   bash setup_env.sh --run    配好环境后直接跑 4 条自带样例
# 可选环境变量:
#   PYTHON_BIN=python3.11                 指定解释器，默认 python3
#   PIP_INDEX_URL=https://.../simple      普通依赖下载源，默认华为云 PyPI 镜像
#   TORCH_INDEX_URL=https://.../cpu/      torch / torchaudio 下载源，默认 SJTU 镜像
#   TORCH_VERSION=2.6.0                   torch / torchaudio 版本，默认 2.6.0（CPU wheel）
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

RUN_AFTER=0
if [ "${1:-}" = "--run" ]; then
  RUN_AFTER=1
elif [ $# -gt 0 ]; then
  echo "用法: bash setup_env.sh [--run]"
  exit 2
fi

PY="${PYTHON_BIN:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "[错误] 找不到 $PY，请先装 Python 3.10 或 3.11"
  exit 1
fi
PYVER="$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "[1/6] Python $PYVER @ $(command -v "$PY")"
case "$PYVER" in
  3.10|3.11|3.12) ;;
  *) echo "[提示] Python $PYVER 未实测，3.10 / 3.11 最稳" ;;
esac

MEM_MB="$(awk '/MemTotal/{printf "%d", $2/1024}' /proc/meminfo 2>/dev/null || echo 0)"
if [ "$MEM_MB" -gt 0 ] && [ "$MEM_MB" -lt 3500 ]; then
  echo "[提示] 当前内存约 ${MEM_MB} MB，实测推理峰值约 1366 MB；建议升到 4 GiB 以上或先加 2 GB swap"
fi

# /tmp 常是 tmpfs，临时文件放到包目录所在的磁盘上
export TMPDIR="$HERE/.tmp"
mkdir -p "$TMPDIR"

if [ ! -x "$HERE/.venv/bin/python" ]; then
  echo "[2/6] 创建虚拟环境 .venv"
  "$PY" -m venv "$HERE/.venv"
else
  echo "[2/6] 复用已有虚拟环境 .venv"
fi
# shellcheck disable=SC1091
source "$HERE/.venv/bin/activate"

PIP_INDEX_URL="${PIP_INDEX_URL:-https://repo.huaweicloud.com/repository/pypi/simple}"
export PIP_INDEX_URL
echo "[3/6] 升级 pip（源 $PIP_INDEX_URL）"
python -m pip install -U pip --timeout 60 --retries 5

TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://mirror.sjtu.edu.cn/pytorch-wheels/cpu/}"
TORCH_VERSION="${TORCH_VERSION:-2.6.0}"
echo "[4/6] 安装 CPU 版 torch / torchaudio ${TORCH_VERSION}+cpu（来源 $TORCH_INDEX_URL）"
pip install "torch==${TORCH_VERSION}+cpu" "torchaudio==${TORCH_VERSION}+cpu" \
  --index-url "$TORCH_INDEX_URL" --extra-index-url "$PIP_INDEX_URL" \
  --timeout 120 --retries 5

echo "[5/6] 安装其余依赖（源 $PIP_INDEX_URL）"
# 用约束把 torch / torchaudio 钉在已装的 CPU 版上，免得 pip 被别的包拉去下载带 CUDA 的大轮子
cat > "$HERE/constraints.txt" <<EOF
torch==${TORCH_VERSION}
torchaudio==${TORCH_VERSION}
EOF
pip install -r requirements.txt -c constraints.txt --timeout 60 --retries 5

echo "[6/6] 自检"
python - <<'PY'
import torch, torchaudio, numpy, scipy, soundfile, parselmouth, speechbrain, librosa, pandas, sklearn, tqdm, requests
print("torch", torch.__version__, "| torchaudio", torchaudio.__version__, "| cuda", torch.cuda.is_available())
print("numpy", numpy.__version__, "| speechbrain", speechbrain.__version__, "| parselmouth", parselmouth.__version__)
PY

echo "环境就绪: $HERE/.venv"
if [ "$RUN_AFTER" = "1" ]; then
  python run_demo.py --cpu --out outputs
else
  echo "下一步: source \"$HERE/.venv/bin/activate\" && python run_demo.py --cpu --out outputs"
fi
