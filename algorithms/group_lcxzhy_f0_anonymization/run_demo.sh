#!/usr/bin/env bash
# 用法: bash run_demo.sh [run_demo.py 的参数]
# 不带参数时跑 4 条自带样例，输出到 outputs/。
# 例: bash run_demo.sh --cpu --input samples/01_female.wav --out outputs_custom
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

if [ ! -x "$HERE/.venv/bin/python" ]; then
  echo "还没配置环境，先执行: bash setup_env.sh"
  exit 1
fi
# shellcheck disable=SC1091
source "$HERE/.venv/bin/activate"

if [ $# -eq 0 ]; then
  set -- --cpu --out outputs
fi
exec python run_demo.py "$@"
