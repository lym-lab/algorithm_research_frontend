#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
export MASKMARK_DEVICE=${MASKMARK_DEVICE:-cpu}
exec python -m uvicorn server.app:app --host 0.0.0.0 --port 8000 --workers 1
