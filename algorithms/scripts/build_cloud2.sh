#!/bin/bash
# 云端环境构建（第三版）：全部走华为云自家 PyPI 镜像
set -u
ROOT=/root/voice_protect
LOG=$ROOT/build2.log
exec > "$LOG" 2>&1
echo "[$(date +%T)] build2 start"

PY=$ROOT/venv/bin/python
IDX="-i https://mirrors.huaweicloud.com/repository/pypi/simple"

# 1) torch 2.1.0 (PyPI Linux 默认附带 CUDA 12.1 运行时依赖) + torchaudio + torchvision
$PY -m pip install -q $IDX "torch==2.1.0" "torchaudio==2.1.0" "torchvision==0.16.0"
echo "[$(date +%T)] torch stack installed rc=$?"

# 2) 其余推理依赖（版本对齐本机已验证环境）
$PY -m pip install -q $IDX \
  "numpy==1.26.4" "snac==1.2.1" "einops==0.8.2" "soundfile==0.14.0" "librosa==0.11.0" \
  "huggingface_hub==2.7.0" "tqdm==4.70.1" \
  "fastapi==0.162.5" "uvicorn==0.54.0" "python-multipart==0.0.32" \
  "av==17.1.0" "scipy==1.15.3" "pillow==12.3.0" \
  "opencv-python-headless==4.10.0.84" "webrtcvad-wheels==2.0.14.post1" \
  "inflect==7.6.0" "Unidecode==1.4.0" \
  "torch-audiomentations==0.12.0" "torchmetrics==1.8.2" \
  "matplotlib==3.10.9" "PyYAML==6.0.4" "pandas==2.3.3" "scikit-learn==1.7.2"
echo "[$(date +%T)] deps installed rc=$?"

$PY -m pip install -q $IDX --no-deps "Resemblyzer==0.1.3"
echo "[$(date +%T)] resemblyzer installed rc=$?"

SP=$($PY -c "import site;print(site.getsitepackages()[0])")
for f in audio.py voice_encoder.py; do
  if [ -f "$SP/resemblyzer/$f" ]; then
    sed -i 's/np\.bool\b/bool/g' "$SP/resemblyzer/$f"
  fi
done
echo "[$(date +%T)] resemblyzer patched: $SP"

$PY - <<'EOF'
import torch, numpy, librosa
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
    a = torch.randn(256, 256, device="cuda") @ torch.randn(256, 256, device="cuda")
    print("matmul ok", tuple(a.shape))
print("numpy", numpy.__version__, "librosa", librosa.__version__)
for m in ("snac", "soundfile", "fastapi", "uvicorn", "av", "cv2", "webrtcvad", "resemblyzer", "matplotlib", "sklearn", "yaml"):
    try:
        __import__(m); print(" ", m, "OK")
    except Exception as e:
        print(" ", m, "FAIL", type(e).__name__, e)
EOF
echo "[$(date +%T)] build2 done"
