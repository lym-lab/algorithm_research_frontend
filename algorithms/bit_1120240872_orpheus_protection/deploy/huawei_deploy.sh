#!/usr/bin/env bash
# 华为云 ECS GPU（Ubuntu 22.04 + NVIDIA 驱动）一键部署脚本
# 用法：
#   1) 将本项目目录与精简权重包（checkpoints/bsrnn-vocals, checkpoints/spk_resnetse, repos/bsrnn）上传到服务器
#   2) bash deploy/huawei_deploy.sh [8000] [7860]
set -euo pipefail

API_PORT="${1:-8000}"
UI_PORT="${2:-7860}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

echo "[1/4] 检查系统依赖 (ffmpeg / python3)..."
if ! command -v ffmpeg >/dev/null 2>&1; then
  sudo apt-get update && sudo apt-get install -y ffmpeg libsndfile1
fi

echo "[2/4] 创建/更新虚拟环境..."
if [ ! -d "venv" ]; then
  python3 -m venv venv
fi
source venv/bin/activate
pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "[3/4] 校验必需权重与默认参考音频..."
test -f "checkpoints/bsrnn-vocals/vocals.ckpt" || { echo "缺少 checkpoints/bsrnn-vocals/vocals.ckpt"; exit 1; }
test -f "assets/farref_voc.wav" || { echo "缺少 assets/farref_voc.wav"; exit 1; }

echo "[4/4] 后台启动 FastAPI (:${API_PORT}) 与 Gradio (:${UI_PORT})..."
mkdir -p logs
nohup uvicorn service.app:app --host 0.0.0.0 --port "${API_PORT}" > logs/service.log 2>&1 &
nohup python frontend/app.py --port "${UI_PORT}" > logs/frontend.log 2>&1 &
sleep 3
curl -s "http://127.0.0.1:${API_PORT}/health" && echo ""
echo "部署完成！请在华为云安全组放行端口 ${API_PORT} 与 ${UI_PORT}。"
echo "HTTP 契约验收命令："
echo "  curl -F 'audio=@submission/samples/input_mix.wav' -F 'method_id=orpheus_protection' -F 'parameters={\"preset\":\"fast\"}' http://<公网IP>:${API_PORT}/process"
