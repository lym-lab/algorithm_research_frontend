#!/usr/bin/env bash
# CPU smoke/pilot run: 5 methods x per-gender samples, 30 diffusion steps.
# Results are pipeline validation only, not paper numbers.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${PYTHON:-../.venv/bin/python}"
RUN_ID="${RUN_ID:-cpu_pilot_$(date +%Y%m%d_%H%M)}"
PER_GENDER="${PER_GENDER:-1}"
STEPS="${STEPS:-30}"
SEED="${SEED:-1234}"

exec "$PYTHON" -m a095_experiments.cli all \
    --device cpu \
    --per-gender "$PER_GENDER" \
    --steps "$STEPS" \
    --seed "$SEED" \
    --run-id "$RUN_ID"
