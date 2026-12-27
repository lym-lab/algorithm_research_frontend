#!/usr/bin/env bash

set -euo pipefail

ROOT="${N019_OFFICIAL_ROOT:-}"
if [[ -z "$ROOT" ]]; then
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
ACTIVATE="${N019_ACTIVATE_SCRIPT:-$ROOT/scripts/env.sh}"
source "$ACTIVATE"
cd "$ROOT"

SUFFIX="${N019_DATA_SUFFIX:-_n019}"
RUN_NAME="${N019_WNT_S_RUN_NAME:-wnt_s}"
VPC_DATA="${N019_VPC_DATA:-$N019_OFFICIAL_DATA/vpc/data}"
DATA="$VPC_DATA/train-clean-360$SUFFIX"
BASE_MODEL="${N019_WNT_BASE_MODEL:-$N019_OFFICIAL_MODELS/wpro}"
OUT="${N019_WNT_S_OUT:-$N019_OFFICIAL_RUNS/$RUN_NAME}"
EPOCHS="${N019_WNT_S_EPOCHS:-10}"
NPROC="${N019_NPROC:-4}"
TOTAL_BATCH="${N019_WNT_S_TOTAL_BATCH:-16}"
WORKERS="${N019_WNT_S_WORKERS:-4}"
LR="${N019_WNT_S_LR:-1e-3}"
HEAD_LR="${N019_WNT_S_HEAD_LR:-1e-3}"
FREEZE_WAVLM="${N019_WNT_S_FREEZE_WAVLM:-1}"
if (( NPROC < 1 )); then
  echo "N019_NPROC must be positive" >&2
  exit 1
fi
if (( TOTAL_BATCH % NPROC != 0 )); then
  echo "Total W-NT batch $TOTAL_BATCH must divide across $NPROC DCUs" >&2
  exit 1
fi
BATCH_PER_RANK=$((TOTAL_BATCH / NPROC))
if (( BATCH_PER_RANK < 1 )); then
  echo "Per-rank W-NT batch must be positive" >&2
  exit 1
fi
MAX_HOURS="${N019_WNT_S_MAX_HOURS:-$((48 / NPROC))}"
AAM_MARGIN="${N019_WNT_S_AAM_MARGIN:-0.2}"
AAM_SCALE="${N019_WNT_S_AAM_SCALE:-30}"
MAX_RESUME_ATTEMPTS="${N019_WNT_S_MAX_RESUME_ATTEMPTS:-12}"
BF16="${N019_WNT_S_BF16:-1}"
if (( MAX_RESUME_ATTEMPTS < 1 )); then
  echo "N019_WNT_S_MAX_RESUME_ATTEMPTS must be positive" >&2
  exit 1
fi

for required in \
  "$DATA/wav.scp" \
  "$DATA/utt2spk" \
  "$BASE_MODEL/config.json" \
  "$BASE_MODEL/model.safetensors" \
  "$BASE_MODEL/spk_embeddings.py"; do
  if [[ ! -f "$required" ]]; then
    echo "Missing W-NT S input: $required" >&2
    exit 1
  fi
done

mkdir -p "$OUT"
{
  echo "job=${SLURM_JOB_ID:-manual}"
  echo "host=$(hostname)"
  echo "date=$(date -Is)"
  echo "suffix=$SUFFIX"
  echo "train_data=$DATA"
  echo "base_model=$BASE_MODEL"
  echo "out=$OUT"
  echo "epochs=$EPOCHS"
  echo "nproc=$NPROC total_batch=$TOTAL_BATCH batch_per_rank=$BATCH_PER_RANK"
  echo "lr=$LR head_lr=$HEAD_LR freeze_wavlm=$FREEZE_WAVLM"
  echo "max_hours=$MAX_HOURS"
  echo "max_resume_attempts=$MAX_RESUME_ATTEMPTS"
} | tee "$OUT/launch.txt"

EXTRA_ARGS=()
if [[ "$FREEZE_WAVLM" == "1" ]]; then
  EXTRA_ARGS+=(--freeze-wavlm)
fi
if [[ "${N019_WNT_S_RESET_SCHEDULER:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--reset-scheduler)
fi
PRECISION_ARGS=()
if [[ "${N019_WNT_S_FROZEN_FP16:-0}" == "1" ]]; then
  PRECISION_ARGS+=(--frozen-fp16)
elif [[ "$BF16" == "1" ]]; then
  PRECISION_ARGS+=(--bf16)
fi

verify_completed_export() {
  python - "$OUT/export.json" "$EPOCHS" \
    "$OUT/model/model.safetensors" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

path = Path(sys.argv[1])
requested_epochs = int(sys.argv[2])
model_path = Path(sys.argv[3])
if not path.is_file() or not model_path.is_file():
    raise SystemExit(75)
report = json.loads(path.read_text(encoding="utf-8"))
if report.get("completed_all_epochs") is not True:
    raise SystemExit(75)
if int(report.get("epoch", -1)) != requested_epochs:
    raise SystemExit(75)
actual_sha256 = sha256(model_path)
if report.get("model_safetensors_sha256") != actual_sha256:
    raise SystemExit(75)
PY
}

if [[ -s "$OUT/export.json" ]] && verify_completed_export; then
  echo "WNT_S_EXPORT_ALREADY_COMPLETE out=$OUT"
  exit 0
fi

if (( NPROC == 1 )); then
  LAUNCH=(
    python -m n019.wnt_attack
  )
else
  LAUNCH=(
    python -m torch.distributed.run
    --standalone
    --nnodes=1
    --nproc_per_node="$NPROC"
    -m n019.wnt_attack
  )
fi

for ((attempt = 1; attempt <= MAX_RESUME_ATTEMPTS; attempt++)); do
  echo "WNT_S_ATTEMPT attempt=$attempt max=$MAX_RESUME_ATTEMPTS $(date -Is)"
  set +e
  "${LAUNCH[@]}" \
    --train-data-dir "$DATA" \
    --base-model "$BASE_MODEL" \
    --out "$OUT" \
    --expected-utterances 104014 \
    --expected-speakers 921 \
    --segment-seconds 3.0 \
    --batch-size "$BATCH_PER_RANK" \
    --epochs "$EPOCHS" \
    --lr "$LR" \
    --head-lr "$HEAD_LR" \
    --weight-decay 0.000002 \
    --aam-margin "$AAM_MARGIN" \
    --aam-scale "$AAM_SCALE" \
    --workers "$WORKERS" \
    --max-hours "$MAX_HOURS" \
    --checkpoint-interval 500 \
    --device cuda \
    "${PRECISION_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
  status=$?
  set -e
  if [[ "$status" -eq 0 ]]; then
    break
  fi
  if [[ "$status" -ne 75 ]]; then
    echo "WNT_S_TRAINING_FAILED status=$status attempt=$attempt" >&2
    exit "$status"
  fi
  echo "WNT_S_TIME_SLICE_EXHAUSTED attempt=$attempt; resuming $(date -Is)"
done

if ! verify_completed_export; then
  echo "WNT_S_DID_NOT_COMPLETE_${EPOCHS}_EPOCHS out=$OUT" >&2
  exit 1
fi
echo "WNT_S_TRAINING_COMPLETE out=$OUT"
