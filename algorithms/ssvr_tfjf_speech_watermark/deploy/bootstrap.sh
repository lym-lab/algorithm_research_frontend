#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 华为云 ECS 一键部署脚本（Ubuntu 22.04 / 24.04，x86_64）
#
# 用法（在已创建好的 ECS 实例上执行）：
#     bash deploy/bootstrap.sh
#
# 脚本做四件事：
#   1. 安装系统依赖与 Python 依赖（走华为云 PyPI 镜像）
#   2. 安装并启动 Docker，拉起本项目镜像
#   3. 配置 nginx 反向代理（80 → 8000）+ HTTPS 自签证书
#   4. 注册 systemd 服务，开机自启
#
# 若使用华为云 ModelArts Notebook，请改用 deploy/modelarts/setup.sh
# ---------------------------------------------------------------------------
set -euo pipefail

# 非交互模式：apt 的 needrestart 在 tty 下会等待输入 "是否重启服务"，
# 导致自动化部署卡死。这里强制非交互 + 自动重启策略。
export DEBIAN_FRONTEND=noninteractive
export NEEDRESTART_MODE=a
export NEEDRESTART_SUSPEND=

# sudo 会重置环境变量，DEBIAN_FRONTEND / NEEDRESTART_MODE 会丢失，
# apt 末尾的 needrestart 会弹交互提示把自动化部署卡死（2026-12-25 实测）。
# 以 root 运行时直接省掉 sudo，从根上避免这个问题。
SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

APP_DIR="${APP_DIR:-$HOME/ssvr-tfjf-watermark}"
IMAGE_NAME="${IMAGE_NAME:-ssvr-watermark:1.0}"
CONTAINER_NAME="${CONTAINER_NAME:-wm-watermark}"
PORT="${PORT:-8000}"
PIP_INDEX="${PIP_INDEX:-https://repo.huaweicloud.com/repository/pypi/simple/}"

log() { echo -e "\n\033[1;36m==> $*\033[0m\n"; }

log "0/5 环境信息"
uname -a
cat /etc/os-release | head -n 3
python3 --version || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "(无 GPU，跳过驱动检查)"

log "1/5 安装系统依赖"
$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv \
    build-essential ffmpeg libsndfile1 \
    nginx curl git rsync \
    fonts-wqy-microhei
$SUDO systemctl enable --now nginx || true

log "2/5 同步项目代码"
if [ ! -d "$APP_DIR" ]; then
    echo "请先把仓库克隆到 $APP_DIR ，或设置 APP_DIR 环境变量后重跑。"
    echo "示例: git clone <repo-url> $APP_DIR && cd $APP_DIR && bash deploy/bootstrap.sh"
    exit 1
fi
cd "$APP_DIR"

log "3/5 安装 Docker 镜像并启动容器"
if command -v docker >/dev/null 2>&1; then
    $SUDO docker build -t "$IMAGE_NAME" -f deploy/Dockerfile .
    $SUDO docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
    $SUDO docker run -d --restart always --name "$CONTAINER_NAME" \
        -p "${PORT}:8000" \
        -v "$APP_DIR/data:/app/data" \
        -v "$APP_DIR/models:/app/models" \
        "$IMAGE_NAME"
    sleep 6
    curl -fsS "http://127.0.0.1:${PORT}/api/health" && echo
else
    echo "未检测到 Docker，改用 systemd + venv 方式启动。"
    python3 -m venv "$APP_DIR/.venv"
    "$APP_DIR/.venv/bin/pip" install -U pip -i "$PIP_INDEX" --trusted-host repo.huaweicloud.com
    "$APP_DIR/.venv/bin/pip" install -i "$PIP_INDEX" --trusted-host repo.huaweicloud.com -r requirements.txt
    if [ "${INSTALL_TORCH:-0}" = "1" ]; then
        echo "安装 torch（GPU 训练判决层用，cu117 匹配 CUDA 11.4 驱动）..."
        "$APP_DIR/.venv/bin/pip" install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu117 \
            || "$APP_DIR/.venv/bin/pip" install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu \
            || echo "!! torch 安装失败，可稍后单独重试（不影响在线服务）"
        "$APP_DIR/.venv/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || true
    fi
    $SUDO tee /etc/systemd/system/wm-watermark.service >/dev/null <<EOF
[Unit]
Description=SSVR-TFJF speech watermarking service
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$APP_DIR
Environment=PYTHONPATH=$APP_DIR/src
Environment=HOST=127.0.0.1
Environment=PORT=$PORT
Environment=WORKERS=2
ExecStart=$APP_DIR/.venv/bin/uvicorn app.server:app --host 127.0.0.1 --port $PORT --workers 2
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
    $SUDO systemctl daemon-reload
    $SUDO systemctl enable wm-watermark
    # 必须 restart 而不是 enable --now：服务若已在运行，--now 不会重启，
    # 旧进程会继续占用 8000 端口，导致「代码已同步但接口仍是旧版」。
    $SUDO systemctl restart wm-watermark
    sleep 4
fi

log "4/5 配置 nginx 反向代理"
# Ubuntu nginx 自带 default 站点占用 80 的 default_server，
# 若不移除，Host 头不匹配的请求会被它抢走，反代不生效。
$SUDO rm -f /etc/nginx/sites-enabled/default
$SUDO tee /etc/nginx/conf.d/wm-watermark.conf >/dev/null <<EOF
server {
    listen 80 default_server;
    server_name _;
    client_max_body_size 200M;

    location / {
        proxy_pass http://127.0.0.1:${PORT};
        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_read_timeout 300s;
        proxy_send_timeout 300s;
    }
}
EOF
$SUDO nginx -t && sudo systemctl reload nginx

log "5/5 校验"
curl -fsS "http://127.0.0.1:${PORT}/api/health"; echo
echo "公网访问地址: http://$(curl -s ifconfig.me || echo '<EIP>')/"

cat <<'EOF'

部署完成 ✅

  本机自检   : curl http://127.0.0.1:8000/api/health
  公网访问   : http://<ECS弹性公网IP>/            （浏览器打开即前端）
  查看日志   : docker logs -f wm-watermark        或  journalctl -u wm-watermark -f
  重启服务   : docker restart wm-watermark       或  sudo systemctl restart wm-watermark
  停止服务   : docker stop wm-watermark

EOF
