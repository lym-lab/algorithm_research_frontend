#!/usr/bin/env bash
# A040 (Latent-Mark) 本地环境搭建 —— Windows 手工版
#
# 官方 setup_env.sh 是 Linux 专用（它用 $(conda info --base)/envs/<env>/bin/python），
# 在 Windows 上必然失败，所以这里按同样的版本约束手工复刻。
#
# 与官方脚本的两处环境适配（都是本机网络导致的，不影响算法）：
#   * torch 的 CUDA 轮子有 2.47 GB，pytorch.org 直连只有约 68 KB/s。
#     改为用 parallel_get.sh 从阿里云镜像并行分段下载到 wheels/，再本地安装。
#   * PyPI 依赖走清华镜像。
#
# 幂等：环境已存在时跳过创建；wheels/ 里没有轮子时回退到官方索引（会很慢）。
set -u

ROOT="$(cd "$(dirname "$0")" && pwd)"
LOG="$ROOT/logs/a040_env.log"
mkdir -p "$ROOT/logs"

CONDA="/d/ANACONDA3/Scripts/conda.exe"
ENV_NAME="latentmark"
PY="/d/ANACONDA3/envs/${ENV_NAME}/python.exe"
WHEELS="$ROOT/wheels"
PIP_INDEX="-i https://pypi.tuna.tsinghua.edu.cn/simple"

log(){ echo "[$(date +%H:%M:%S)] $*"; }

{
if [ ! -f "$PY" ]; then
  log "=== step 1: conda create $ENV_NAME python=3.10 ==="
  "$CONDA" create -y -n "$ENV_NAME" python=3.10 && log "step1 OK" || log "step1 FAIL"
else
  log "=== step 1: 环境已存在，跳过 ==="
fi

if [ ! -f "$PY" ]; then
  log "env python not found at $PY -- abort"
  exit 1
fi

log "=== step 2: pip upgrade ==="
"$PY" -m pip install $PIP_INDEX --upgrade pip setuptools wheel && log "step2 OK" || log "step2 FAIL"

log "=== step 3: torch 2.1.0 cu121 (RTX 4060 = sm_89) ==="
if [ -f "$WHEELS/torch-2.1.0+cu121-cp310-cp310-win_amd64.whl" ]; then
  log "使用本地轮子 $WHEELS"
  "$PY" -m pip install $PIP_INDEX \
      "$WHEELS/torch-2.1.0+cu121-cp310-cp310-win_amd64.whl" \
      "$WHEELS/torchaudio-2.1.0+cu121-cp310-cp310-win_amd64.whl" \
      "$WHEELS/torchvision-0.16.0+cu121-cp310-cp310-win_amd64.whl" \
      && log "step3 OK (本地轮子)" || log "step3 FAIL"
else
  log "wheels/ 里没有轮子，回退官方索引（很慢，建议先跑 parallel_get.sh）"
  "$PY" -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 \
      torch==2.1.0 torchaudio==2.1.0 torchvision==0.16.0 && log "step3 OK" || log "step3 FAIL"
fi

log "=== step 4: 最小依赖（snac 视图 + 音频读写）==="
"$PY" -m pip install $PIP_INDEX "numpy<2" "snac==1.2.1" einops soundfile librosa huggingface_hub tqdm \
    && log "step4 OK" || log "step4 FAIL"

log "=== step 5: 服务栈 ==="
"$PY" -m pip install $PIP_INDEX fastapi "uvicorn[standard]" python-multipart \
    && log "step5 OK" || log "step5 FAIL"

log "=== step 6: 验证 ==="
"$PY" - <<'PYEOF'
import torch, torchaudio, numpy
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
    a = torch.randn(256, 256, device="cuda") @ torch.randn(256, 256, device="cuda")
    print("cuda matmul OK", tuple(a.shape))
else:
    print("警告：CUDA 不可用，只能用 CPU 跑（嵌入会慢很多）")
print("torchaudio", torchaudio.__version__, "numpy", numpy.__version__)
for mod in ("snac", "fastapi", "uvicorn", "soundfile", "librosa"):
    try:
        __import__(mod)
        print(f"  {mod} OK")
    except Exception as e:
        print(f"  {mod} FAIL {type(e).__name__}: {e}")
PYEOF

log "=== done ==="
} > "$LOG" 2>&1
