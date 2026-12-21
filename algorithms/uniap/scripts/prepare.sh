#!/usr/bin/env bash
# Downloads ~7.3 GB. The 5 Mbit/s link may take several hours.
# Default seed/counts implement the paper's utterance-count protocol, not exact IDs.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${UNIAP_PYTHON:-.venv/bin/python}"
"$PYTHON" -m uniap.resources checkpoint train-clean-100 test-clean --output data/resources --extract
"$PYTHON" -m uniap.convert_deepspeech --checkpoint data/resources/checkpoint --output models/deepspeech093.npz
"$PYTHON" -m uniap.librispeech --train-root data/resources/speech/LibriSpeech/train-clean-100 --test-clean-root data/resources/speech/LibriSpeech/test-clean --output data/prepared --seed 0
"$PYTHON" -m uniap.verify_port --model models/deepspeech093.npz --output models/port-parity.json
"$PYTHON" -m uniap.preflight --backend deepspeech --model models/deepspeech093.npz --alphabet configs/alphabet093.json --manifest data/prepared/train.jsonl --device cuda --output models/preflight.json
echo PREPARE_OK
