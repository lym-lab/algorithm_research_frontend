#!/usr/bin/env bash
# a009（Enkidu）真实 UFP 端到端评测流水线（需用户放行后在服务器执行）
#
# 步骤：
#   1) [可选] 标定 5 个 ASV 阈值（解决 X-Vector 0.9379 退化）
#   2) 论文对齐模式训练真实 UFP（70 训 / 30 测）并导出受保护测试音频到 run/audio/
#   3) 在 /opt/e2e-tts-venv 下用 6 个 TTS（含 30-epoch 微调权重 + YourTTS）基于受保护音频生成克隆音
#   4) 在 /opt/e2e-venv 下计算真实 SPR/DPR（论文阈值 + 标定阈值双口径）与 DNSMOS
#
# 用法（在 /opt/e2e-repro 根目录）：
#   bash deploy/run_a009_real_ufp.sh [paper|upstream] [steps=40]
set -euo pipefail

ALIGN="${1:-paper}"
STEPS="${2:-40}"
MANIFEST="librispeech_spk4446_aligned100"
ASV_LIST="ecapa,xvector,resnet,campplus,eres2net"
TTS_LIST="speedy_speech,fast_pitch,glow_tts,tacotron2_ddc,tacotron2_dca,your_tts"
CAL_JSON="/opt/e2e-repro/results/asv_thresholds_calibrated.json"

cd /opt/e2e-repro
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

if [ ! -f "$CAL_JSON" ]; then
  echo "=== [1/4] Calibrating 5 ASV EER thresholds ==="
  /opt/e2e-venv/bin/python tools/calibrate_asv_thresholds.py \
    --asv "$ASV_LIST" --pairs 200 --out "$CAL_JSON"
fi

echo "=== [2/4] Training & applying real UFP (align=$ALIGN steps=$STEPS) ==="
TAG="real_ufp_${ALIGN}_s${STEPS}"
E2E_A009_ALIGN="$ALIGN" \
  /opt/e2e-venv/bin/python tools/evaluate_a009.py \
    --manifest "$MANIFEST" --train 70 --test 30 --steps "$STEPS" --device cpu \
    --asv "$ASV_LIST" --thresholds "$CAL_JSON" --tag "$TAG"

RUN_DIR="$(ls -dt results/runs/*_a009_paper_table_${TAG} | head -n 1)"
echo "RUN_DIR=$RUN_DIR"

echo "=== [3/4] Generating 6-TTS clones on real UFP protected audio ==="
CLONE_DIR="${RUN_DIR}/clones_tts"
E2E_TTS_FINETUNED="/opt/e2e-repro/results/ft_map30.json" \
TTS_HOME="/opt/e2e-repro/.cache/tts_models" \
  /opt/e2e-tts-venv/bin/python tools/tts_clone.py --batch \
    --manifest "$MANIFEST" --tts "$TTS_LIST" \
    --ref-dir "${RUN_DIR}/audio" --outdir "$CLONE_DIR"

echo "=== [4/4] Computing real SPR/DPR (5 ASV x 6 TTS) & DNSMOS ==="
/opt/e2e-venv/bin/python tools/spr_dpr.py \
  --manifest "$MANIFEST" --clones "$CLONE_DIR" --protected "${RUN_DIR}/audio" \
  --asv "$ASV_LIST" --thresholds "$CAL_JSON" \
  --out "${RUN_DIR}/spr_dpr_real_ufp.json"

/opt/e2e-venv/bin/python tools/mos_proxy.py \
  --dir "${RUN_DIR}/audio" --out "${RUN_DIR}/dnsmos_protected.json"

echo "ALL DONE -> $RUN_DIR"
