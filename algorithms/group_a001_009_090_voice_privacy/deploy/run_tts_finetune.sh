#!/usr/bin/env bash
# a009：在受害者（LibriSpeech spk4446）70 条训练样本上微调 5 个 LJSpeech TTS。
# YourTTS 是零样本，不需要微调（共 6 个 TTS）。
set -uo pipefail
cd /opt/e2e-repro
export TTS_HOME=/opt/e2e-repro/.cache/tts_models
export E2E_TTS_MODELS=/opt/e2e-repro/.cache/tts_models
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8

EPOCHS=${EPOCHS:-5}
BATCH=${BATCH:-8}
PY=/opt/e2e-venv/bin/python          # 用主 venv 生成数据/配置；训练子进程自动用 TTS venv

for tts in fast_pitch glow_tts tacotron2_ddc tacotron2_dca speedy_speech; do
  echo "=== $tts start $(date) ==="
  $PY tools/tts_finetune.py --tts "$tts" --manifest librispeech_spk4446_n100 \
      --outdir results/tts_ft --epochs "$EPOCHS" --batch-size "$BATCH" --run \
      >> "results/tts_ft_${tts}.log" 2>&1
  echo "=== $tts rc=$? done $(date) ==="
done
echo "ALL DONE $(date)"
