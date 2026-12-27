#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 语音识别与合成大作业：+15 分加分项全量批处理运行脚本（BX-2 ~ BX-7）
# 遵循 EXPERIMENT_TASK_LIST.md §6 规范：
#   1) 顶部显式暴露 gpus=(...) 数组（纯 CPU 填 ()，有空闲卡填 (0) 等）；
#   2) run_logged 终端实时保留进度条，落盘 .log 自动过滤 ANSI 与 \r 刷屏行。
# ==============================================================================

# ==================== 1. 硬件与全局配置区（按机器修改此处） ====================
gpus=()                          # 纯 CPU 机器填 ()；单卡填 (0)；多卡填 (0 1)
THREADS_PER_JOB=8                # 单任务 CPU 线程数上限
LOG_DIR="results/bonus/logs"
mkdir -p "$LOG_DIR" "results/bonus"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="$THREADS_PER_JOB"
export A090_NUM_THREADS="$THREADS_PER_JOB"

PY="${PY:-/opt/e2e-venv/bin/python}"
A090_PY="${A090_PY:-/opt/e2e-a090-venv/bin/python}"

# 复用已跑好的 P0 产物目录（如目录名不同请用环境变量覆盖）
A001_AUDIO_DIR="${A001_AUDIO_DIR:-}"
A009_BASE_AUDIO_DIR="${A009_BASE_AUDIO_DIR:-}"
A090_ORIG_DIR="${A090_ORIG_DIR:-third_party/data/vpc_data_fast/libri_test_trials_f}"
A090_ANON_DIR="${A090_ANON_DIR:-third_party/results/vpc_fast/formatted_data/ims_sttts/libri_test_trials_f}"
CAL_THRESH="${CAL_THRESH:-results/repro_final/a009/asv_thresholds_calibrated.json}"

# ==================== 2. 终端实时显示 + 干净日志落盘封装 ====================
run_logged() {
  local log_file="$1"
  shift
  echo "=== [START $(date '+%F %T')] CMD: $* ===" | tee -a "$log_file"
  "$@" 2>&1 | tee >(
    sed -u 's/\x1b\[[0-9;]*[a-zA-Z]//g' \
    | tr '\r' '\n' \
    | grep --line-buffered -vE '(^[[:space:]]*$|[0-9]+%\|.*\[[0-9:]+<[0-9:]+,.*it/s\])' \
    >> "$log_file"
  )
  local rc="${PIPESTATUS[0]}"
  echo "=== [END   $(date '+%F %T')] RC=$rc ===" | tee -a "$log_file"
  return "$rc"
}

# ==================== 3. GPU / CPU 自动选择 ====================
if [ "${#gpus[@]}" -gt 0 ]; then
  PRIMARY_GPU="${gpus[0]}"
  DEVICE="cuda"
  export CUDA_VISIBLE_DEVICES="$PRIMARY_GPU"
  echo "[config] Using GPUs: ${gpus[*]} (primary=$PRIMARY_GPU)"
else
  DEVICE="cpu"
  echo "[config] No GPUs configured -> CPU mode (threads=$THREADS_PER_JOB)"
fi

# ==================== 4. [BX-6] Enkidu-Plus 递进消融 (M1/M2/M3 + 中文 AISHELL) ====================
for mode in paper_band paper_band_gate paper_plus; do
  E2E_A009_ALIGN="$mode" run_logged "$LOG_DIR/bx6_${mode}.log" \
    "$PY" -u tools/evaluate_a009.py \
      --manifest librispeech_spk4446_aligned100 --train 70 --test 30 --steps 50 \
      --device "$DEVICE" --align "$mode" \
      --asv ecapa,xvector,resnet,campplus,eres2net \
      --thresholds "$CAL_THRESH" --skip-sweep --tag "bonus_${mode}"
done

E2E_A009_ALIGN="paper_plus" run_logged "$LOG_DIR/bx6_zh_plus.log" \
  "$PY" -u tools/evaluate_a009.py \
    --manifest aishell_n100 --train 70 --test 30 --steps 50 \
    --device "$DEVICE" --align paper_plus --lang zh --skip-sweep --tag "bonus_zh_paper_plus"

# ==================== 5. [BX-2] 三篇横向 x 12 信道控制变量矩阵 ====================
MATRIX_ARGS=(
  --manifest librispeech_spk4446_aligned100
  --a009-variants-glob "results/runs/*_a009_paper_table_bonus_paper_*/audio"
  --attacks "none,mp3_128,mp3_64,aac_128,opus_64,opus_32,opus_24,opus_16,opus_8,resample_8k,lpf_6k4,sg_denoise"
  --device "$DEVICE" --limit 30 --skip-whisper
  --out results/bonus/l2_cross_channel_matrix.json
)
[ -n "$A001_AUDIO_DIR" ] && MATRIX_ARGS+=(--a001-dir "$A001_AUDIO_DIR")
[ -n "$A009_BASE_AUDIO_DIR" ] && MATRIX_ARGS+=(--a009-baseline-dir "$A009_BASE_AUDIO_DIR")
[ -d "$A090_ANON_DIR" ] && MATRIX_ARGS+=(--a090-orig-dir "$A090_ORIG_DIR" --a090-dir "$A090_ANON_DIR")

run_logged "$LOG_DIR/bx2_cross_matrix.log" "$PY" -u tools/eval_bonus_matrix.py "${MATRIX_ARGS[@]}"

# ==================== 6. [BX-3A] a009 跨说话人冷启动测试 ====================
UFP_BASE="$(ls .cache/a009/*_paper.npz checkpoints/a009/*_paper.npz 2>/dev/null | head -n 1 || true)"
if [ -n "$UFP_BASE" ]; then
  for mf in librispeech_train100_spk4014_n100 arctic_6spk_n60; do
    E2E_A009_ALIGN="paper" run_logged "$LOG_DIR/bx3a_cold_${mf}.log" \
      "$PY" -u tools/evaluate_a009.py \
        --manifest "$mf" --train 0 --test 30 --load-ufp "$UFP_BASE" --align paper \
        --device "$DEVICE" --asv ecapa,xvector,resnet,campplus,eres2net \
        --thresholds "$CAL_THRESH" --skip-sweep --tag "cold_${mf}"
  done
else
  echo "[warn] 未找到 *_paper.npz，跳过 BX-3A 冷启动测试"
fi

# ==================== 7. [BX-4] 多样本频带存活 + 静音帧补丁暴露度分析 ====================
if [ -n "$A009_BASE_AUDIO_DIR" ]; then
  run_logged "$LOG_DIR/bx4_bands_a009_base.log" \
    "$PY" -u tools/band_analysis.py --sr 16000 \
      --manifest librispeech_spk4446_aligned100 --protected-dir "$A009_BASE_AUDIO_DIR" --limit 15 \
      --attacks "none,mp3_64,aac_128,opus_16,resample_8k,lpf_6k4,sg_denoise" \
      --title-prefix "a009 Baseline (M0)" --out results/bonus/bands_a009_baseline
fi

PLUS_AUDIO_DIR="$(ls -d results/runs/*_a009_paper_table_bonus_paper_plus/audio 2>/dev/null | tail -n 1 || true)"
if [ -n "$PLUS_AUDIO_DIR" ]; then
  run_logged "$LOG_DIR/bx4_bands_a009_plus.log" \
    "$PY" -u tools/band_analysis.py --sr 16000 \
      --manifest librispeech_spk4446_aligned100 --protected-dir "$PLUS_AUDIO_DIR" --limit 15 \
      --attacks "none,mp3_64,aac_128,opus_16,resample_8k,lpf_6k4,sg_denoise" \
      --title-prefix "Enkidu-Plus (M3)" --out results/bonus/bands_a009_plus
fi

# ==================== 8. [BX-3C & BX-5 & BX-7] a090 混说 CSP + Oracle + CS-Guard-Anon ====================
CS_KALDI_DIR="${CS_KALDI_DIR:-third_party/data/csdialogue_fast/kaldi/csdialogue-cs_test_trials_f}"
WILD_MF="${WILD_MF:-data/manifests/wild_cs_n20.jsonl}"
CSP_ARGS=(--run-modes standard,cs_enhance,oracle_gold --limit 50 --out results/bonus/l4_a090_cs_guard.json)
[ -d "$CS_KALDI_DIR" ] && CSP_ARGS+=(--kaldi-dir "$CS_KALDI_DIR")
[ -f "$WILD_MF" ] && CSP_ARGS+=(--wild-manifest "$WILD_MF")

if [ -d "$CS_KALDI_DIR" ] || [ -f "$WILD_MF" ]; then
  run_logged "$LOG_DIR/bx7_a090_cs.log" "$A090_PY" -u tools/a090_csp_analysis.py "${CSP_ARGS[@]}"
fi

echo "=== [ALL BONUS EXPERIMENTS COMPLETE] ==="
