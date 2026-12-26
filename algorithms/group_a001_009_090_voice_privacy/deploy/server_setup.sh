#!/usr/bin/env bash
# 在华为云 ECS（Ubuntu 22.04 / 8 vCPU / 15 GB / 无 GPU）上准备 a001 复现环境。
# 用法：bash /opt/e2e-repro/deploy/server_setup.sh
#
# 国内机器直连 download.pytorch.org 很慢（实测 3.7 MB/s 但会卡在解析），
# 优先走阿里云的 pytorch-wheels 镜像，失败再回退官方源。
set -euo pipefail

ROOT=/opt/e2e-repro
VENV=/opt/e2e-venv
PIP="$VENV/bin/pip"
MIRROR_PYPI=https://pypi.tuna.tsinghua.edu.cn/simple
MIRROR_TORCH=https://mirrors.aliyun.com/pytorch-wheels/cpu/

echo "[1/6] venv"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
$PIP install -q -U pip -i "$MIRROR_PYPI"

echo "[2/6] torch (cpu) —— 优先阿里云镜像"
$PIP install -q torch==2.3.0+cpu torchaudio==2.3.0+cpu \
  -f "$MIRROR_TORCH" -i "$MIRROR_PYPI" || \
$PIP install -q torch==2.3.0 torchaudio==2.3.0 \
  --index-url https://download.pytorch.org/whl/cpu

echo "[3/6] core requirements"
$PIP install -q -r "$ROOT/requirements/core.txt" -i "$MIRROR_PYPI"

echo "[4/6] 额外：requests / pesq"
$PIP install -q requests -i "$MIRROR_PYPI"
$PIP install -q pesq -i "$MIRROR_PYPI"

echo "[5/6] 校验"
$VENV/bin/python - <<'PY'
import torch, numpy, scipy, librosa, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("numpy", numpy.__version__, "scipy", scipy.__version__, "librosa", librosa.__version__)
print("transformers", transformers.__version__)
try:
    from pesq import pesq
    print("pesq OK")
except Exception as e:
    print("pesq FAIL", e)
PY

echo "[6/6] 软链上游 checkpoints（a001 用相对路径读权重）"
ln -sfn "$ROOT/checkpoints" "$ROOT/third_party/E2E-VGuard/checkpoints" || true
echo ENV_DONE
