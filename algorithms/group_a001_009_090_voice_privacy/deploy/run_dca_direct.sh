#!/usr/bin/env bash
# 直接用已修好的 config 启动 dca 微调（不再经 tts_finetune.py 重新生成 config，避免 max_text_len 被写回 None）
set -uo pipefail
cd /opt/e2e-repro
export TTS_HOME=/opt/e2e-repro/.cache/tts_models
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6

/opt/e2e-tts-venv/bin/python -u -m TTS.bin.train_tts \
    --config_path results/tts_ft30/tacotron2_dca/config_finetune.json \
    --coqpit.run_name tacotron2_dca_ft \
    --coqpit.output_path results/tts_ft30/tacotron2_dca/run \
    --restore_path "$TTS_HOME/tts/tts_models--en--ljspeech--tacotron2-DCA/model_file.pth"
