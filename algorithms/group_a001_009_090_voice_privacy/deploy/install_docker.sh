#!/usr/bin/env bash
# 华为云 ECS（Ubuntu 22.04）一键装 Docker + NVIDIA Container Toolkit
# 用法：sudo bash deploy/install_docker.sh
set -euo pipefail

echo "==> 1/4 检查 GPU 驱动"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
  echo "!! 没检测到 nvidia-smi。GPU 机型请先装驱动（见 docs/deploy.md §2.2），CPU 机型可忽略"
fi

echo "==> 2/4 安装 Docker"
if ! command -v docker >/dev/null 2>&1; then
  apt-get update
  apt-get install -y ca-certificates curl gnupg
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://mirrors.huaweicloud.com/docker-ce/linux/ubuntu/gpg \
    | gpg --dearmor -o /etc/apt/keyrings/docker.gpg || true
  if [ ! -s /etc/apt/keyrings/docker.gpg ]; then
    # 华为云镜像没有这个 key 时退回官方源
    curl -fsSL https://download.docker.com/linux/ubuntu/gpg | gpg --dearmor -o /etc/apt/keyrings/docker.gpg
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
      > /etc/apt/sources.list.d/docker.list
  else
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
https://mirrors.huaweicloud.com/docker-ce/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
      > /etc/apt/sources.list.d/docker.list
  fi
  apt-get update
  apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi
systemctl enable --now docker
docker version --format 'docker {{.Server.Version}}' || true

echo "==> 3/4 安装 NVIDIA Container Toolkit（GPU 直通）"
if command -v nvidia-smi >/dev/null 2>&1; then
  if ! dpkg -l | grep -q nvidia-container-toolkit; then
    distribution=$(. /etc/os-release; echo "$ID$VERSION_ID")
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -s -L "https://nvidia.github.io/libnvidia-container/${distribution}/libnvidia-container.list" \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt-get update
    apt-get install -y nvidia-container-toolkit
  fi
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker
else
  echo "跳过（无 GPU）"
fi

echo "==> 4/4 自检"
docker run --rm hello-world >/dev/null 2>&1 && echo "docker OK" || echo "!! docker 自检失败"
if command -v nvidia-smi >/dev/null 2>&1; then
  docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi --query-gpu=name --format=csv,noheader \
    && echo "GPU 直通 OK" || echo "!! GPU 直通失败（看 docs/deploy.md §7）"
fi
echo "完成。下一步：bash deploy/setup_app.sh"
