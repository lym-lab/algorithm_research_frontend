#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A095_ROOT="${A095_ROOT:-$(cd "$HERE/../.." && pwd)}"
export A095_ROOT

if [[ -f "$HERE/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$HERE/.env"
  set +a
fi

export PATH="$A095_ROOT/.venv/bin:$PATH"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${A095_THREADS:-2}"
export MKL_NUM_THREADS="${A095_THREADS:-2}"
export MALLOC_ARENA_MAX=2

HOST="${A095_HOST:-127.0.0.1}"
PORT="${A095_PORT:-8000}"

cd "$HERE"
exec "$A095_ROOT/.venv/bin/uvicorn" app.main:app \
  --host "$HOST" \
  --port "$PORT" \
  --workers 1 \
  --timeout-keep-alive 75 \
  --proxy-headers