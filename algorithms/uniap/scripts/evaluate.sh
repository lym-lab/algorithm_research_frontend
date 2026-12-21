#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${UNIAP_PYTHON:-.venv/bin/python}"
"$PYTHON" -m uniap.evaluate --backend deepspeech --model models/deepspeech093.npz --alphabet configs/alphabet093.json --input-scale pcm16 --device cuda --test data/prepared/test.jsonl --checkpoint outputs/base/seed0/last.pt --output outputs/base/seed0/evaluation --filtered "$@"
