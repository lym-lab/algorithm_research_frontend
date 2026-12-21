#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${UNIAP_PYTHON:-.venv/bin/python}"
HOST="${UNIAP_HOST:-0.0.0.0}"
PORT="${UNIAP_PORT:-7860}"

exec "$PYTHON" app.py --host "$HOST" --port "$PORT" "$@"
