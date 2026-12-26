#!/usr/bin/env bash
# a009 筛选第 1 步：用 6 个 TTS（5 个 30-epoch 微调 + YourTTS 零样本）为 108 条候选生成克隆
set -uo pipefail
cd /opt/e2e-repro
export TTS_HOME=/opt/e2e-repro/.cache/tts_models
export E2E_TTS_MODELS=/opt/e2e-repro/.cache/tts_models
export E2E_TTS_FINETUNED=/opt/e2e-repro/results/ft_map30.json
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6

/opt/e2e-tts-venv/bin/python -u tools/gen_clones_for_screen.py \
    --manifest librispeech_spk4446_candidates108 \
    --outdir results/screen_clones108
