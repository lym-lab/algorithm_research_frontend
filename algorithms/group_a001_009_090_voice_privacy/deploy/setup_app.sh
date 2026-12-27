#!/usr/bin/env bash
# 拉代码 + 上游仓库 + 权重 + 构建 + 启动（幂等，可重复执行）
# 用法：
#   bash deploy/setup_app.sh                 # 默认装到 /opt/e2e
#   DIR=/data/e2e bash deploy/setup_app.sh   # 换目录
#   VITS=/root/pretrained_ljs.pth bash deploy/setup_app.sh   # 指定本地上传的 VITS 权重
set -euo pipefail

DIR="${DIR:-/opt/e2e}"
REPO="${REPO:-https://github.com/nothing-4413/algorithm_research_frontend.git}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"   # 国内直连 HF 镜像
COMPOSE="docker compose -f docker/docker-compose.yml"
if [ "${CPU_ONLY:-0}" = "1" ]; then
  COMPOSE="$COMPOSE -f docker/docker-compose.cpu.yml"
fi

echo "==> 0/6 依赖检查"
need_pkg=""
command -v git    >/dev/null || need_pkg="$need_pkg git"
command -v python3 >/dev/null || need_pkg="$need_pkg python3"
dpkg -s python3-yaml >/dev/null 2>&1 || need_pkg="$need_pkg python3-yaml"
if [ -n "$need_pkg" ]; then
  apt-get update && apt-get install -y $need_pkg ca-certificates curl
fi

echo "==> 1/6 拉代码（$DIR）"
if [ -d "$DIR/.git" ]; then
  git -C "$DIR" fetch --all --prune
  git -C "$DIR" reset --hard origin/main
else
  mkdir -p "$(dirname "$DIR")"
  git clone "$REPO" "$DIR"
fi
cd "$DIR"

echo "==> 2/6 拉三个上游仓库（third_party/，pin 到固定 commit）"
python3 tasks.py upstream

echo "==> 3/6 拉权重（HF 镜像：$HF_ENDPOINT）"
python3 tools/download_weights.py

echo "==> 4/6 VITS 权重（只在 Google Drive，需本地上传）"
VITS_PATH="checkpoints/VITS/pretrained_ljs.pth"
if [ ! -f "$VITS_PATH" ]; then
  if [ -n "${VITS:-}" ] && [ -f "${VITS}" ]; then
    mkdir -p "$(dirname "$VITS_PATH")"
    cp "${VITS}" "$VITS_PATH"
    echo "已从 $VITS 复制"
  else
    echo "!! 缺少 $VITS_PATH"
    echo "   本机执行： scp \"C:/Users/20106/Desktop/语音识别/e2e-vguard/checkpoints/VITS/pretrained_ljs.pth\" root@<EIP>:$DIR/$VITS_PATH"
    echo "   然后重跑本脚本。"
    exit 3
  fi
fi

echo "==> 5/6 链接 + 权重校验"
python3 tasks.py link
python3 tools/patch_styletts2_config.py
python3 tools/check_weights.py

echo "==> 6/6 构建并启动（首次约 10-15 分钟，torch 镜像 2.4 GB）"
mkdir -p results/web
$COMPOSE up -d --build

echo
echo "==> 等待健康检查（最多 6 分钟）"
for i in $(seq 1 36); do
  sleep 10
  if out=$(curl -fsS http://127.0.0.1:8000/health 2>/dev/null); then
    echo "$out"
    echo
    echo "服务已就绪： http://<EIP>:8000/"
    echo "下一步： bash deploy/smoke.sh"
    exit 0
  fi
  printf "."
done
echo
echo "!! 健康检查超时，看日志： $COMPOSE logs -f --tail=200"
exit 4
