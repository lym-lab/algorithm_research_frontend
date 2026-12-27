#!/usr/bin/env bash
# RW-VoiceShield 华为云 ECS (Ubuntu 20.04/22.04 CPU 或 GPU) 一键部署启动脚本
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-7860}"
DEVICE="${DEVICE:-auto}"

echo "=== [1/4] 检查系统依赖 (libsndfile1 / python3 / 编译工具) ==="
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y libsndfile1 ffmpeg unzip build-essential python3-dev python3-venv python3-pip fonts-wqy-zenhei
fi

echo "=== [2/4] 创建并激活虚拟环境 ==="
cd "$APP_DIR"
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
PIP_MIRROR="${PIP_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"
pip install --upgrade pip -i "$PIP_MIRROR"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "未检测到 GPU，安装轻量级 CPU 版 PyTorch..."
  pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
fi
pip install -r requirements.txt -i "$PIP_MIRROR"

echo "=== [3/4] 检查模型权重目录 ==="
python verify_weights.py || {
  echo "[提示] 请先从百度网盘下载模型权重并放入 ${APP_DIR}/weights/ 目录后重新运行。"
  exit 1
}

echo "=== [4/4] 启动 RW-VoiceShield Web 服务 (端口 ${PORT}, 设备 ${DEVICE}) ==="
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
nohup python app.py --host 0.0.0.0 --port "${PORT}" --device "${DEVICE}" > server.log 2>&1 &
PID=$!
sleep 3
echo "服务已在后台启动 (PID=${PID})，日志见 ${APP_DIR}/server.log"
echo "本地健康检查: curl http://127.0.0.1:${PORT}/api/health"
echo "公网访问地址: http://<华为云EIP>:${PORT}/  (请在华为云控制台安全组放行 TCP ${PORT})"
