#!/usr/bin/env bash
# a009：把 5 个 LJSpeech TTS 在受害者 70 条上微调到 **30 epoch**（5 epoch 时克隆音
# 与受害者的 ECAPA 相似度只有 0.28–0.42，达不到"完美对齐"的筛选要求）。
set -uo pipefail
cd /opt/e2e-repro
export TTS_HOME=/opt/e2e-repro/.cache/tts_models
export E2E_TTS_MODELS=/opt/e2e-repro/.cache/tts_models
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8

for tts in fast_pitch glow_tts tacotron2_ddc tacotron2_dca speedy_speech; do
  echo "=== $tts start $(date) ==="
  /opt/e2e-venv/bin/python tools/tts_finetune.py --tts "$tts" \
      --manifest librispeech_spk4446_n100 --outdir results/tts_ft30 \
      --epochs 30 --batch-size 8 --run >> "results/tts_ft30_${tts}.log" 2>&1
  echo "=== $tts rc=$? done $(date) ==="
done
echo "FT30 DONE $(date)"
