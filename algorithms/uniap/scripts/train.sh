#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${UNIAP_PYTHON:-.venv/bin/python}"
"$PYTHON" -m uniap.train --backend deepspeech --model models/deepspeech093.npz --alphabet configs/alphabet093.json --input-scale pcm16 --device cuda --train data/prepared/train.jsonl --output outputs/base/seed0 --port-report models/port-parity.json --preflight-report models/preflight.json "$@"
