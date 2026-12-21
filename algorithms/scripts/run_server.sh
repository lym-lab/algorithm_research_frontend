#!/usr/bin/env bash
# 启动算法服务。监听 0.0.0.0:8000，前端 method JSON 的 endpoint 指向
# http://<本机或ECS公网IP>:8000/a040/process
set -u
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-/d/ANACONDA3/envs/latentmark/python.exe}"
PORT="${PORT:-8000}"

if [ ! -f "$PY" ]; then
  echo "找不到环境里的 python：$PY" >&2
  echo "先运行 bash setup_a040_env.sh，或用 PY=/path/to/python 指定" >&2
  exit 1
fi

cd "$ROOT/server" || exit 1
echo "服务启动中： http://0.0.0.0:${PORT}   (Ctrl+C 停止)"
exec "$PY" -m uvicorn main:app --host 0.0.0.0 --port "$PORT"
