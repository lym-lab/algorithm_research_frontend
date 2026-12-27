#!/usr/bin/env bash
# 单独重跑 tacotron2_dca 的 30-epoch 微调（此前因与 whisper pipeline 并行被 OOM 杀掉）
set -uo pipefail
cd /opt/e2e-repro
export TTS_HOME=/opt/e2e-repro/.cache/tts_models
export E2E_TTS_MODELS=/opt/e2e-repro/.cache/tts_models
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6

/opt/e2e-venv/bin/python -u tools/tts_finetune.py \
    --tts tacotron2_dca --manifest librispeech_spk4446_n100 \
    --outdir results/tts_ft30 --epochs 30 --batch-size 8 --run
