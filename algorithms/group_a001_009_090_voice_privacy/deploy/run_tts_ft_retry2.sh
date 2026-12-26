#!/usr/bin/env bash
# 重跑 glow_tts / tacotron2_ddc（它们的 base config.json 带 // 注释，需要宽松解析）
set -uo pipefail
cd /opt/e2e-repro
export TTS_HOME=/opt/e2e-repro/.cache/tts_models
export E2E_TTS_MODELS=/opt/e2e-repro/.cache/tts_models
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8

for tts in glow_tts tacotron2_ddc; do
  echo "=== $tts start $(date) ==="
  /opt/e2e-venv/bin/python tools/tts_finetune.py --tts "$tts" \
      --manifest librispeech_spk4446_n100 --outdir results/tts_ft \
      --epochs 5 --batch-size 8 --run >> "results/tts_ft_${tts}.log" 2>&1
  echo "=== $tts rc=$? done $(date) ==="
done
echo "RETRY2 DONE $(date)"
