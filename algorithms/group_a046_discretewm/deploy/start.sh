#!/usr/bin/env sh
set -eu
app_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$app_dir"
export OPENBLAS_NUM_THREADS="${A046_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${A046_NUM_THREADS:-1}"
exec "${A046_PYTHON:-python3}" service.py --host "${A046_HOST:-127.0.0.1}" --port "${A046_PORT:-8000}"
