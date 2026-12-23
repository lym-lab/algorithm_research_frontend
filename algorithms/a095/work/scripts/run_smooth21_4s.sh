#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A095_ROOT="$(cd "$HERE/../.." && pwd)"
REPO_ROOT="$(cd "$A095_ROOT/../.." && pwd)"

cd "$A095_ROOT/voice-anon-simple/Projected CFG Anonymization"

export PATH="$A095_ROOT/.venv/bin:$PATH"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_XET=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export MALLOC_ARENA_MAX=2
export PYTHONUNBUFFERED=1

OUTDIR="${OUTPUT_DIR:-$A095_ROOT/work/outputs/run_smooth21_4s_v2}"
mkdir -p "$OUTDIR"

DEFAULT_SOURCE="$REPO_ROOT/public/samples/a095_voice_anonymization/input.wav"
if [[ -z "${SOURCE_AUDIO:-}" && -f "$DEFAULT_SOURCE" ]]; then
  export SOURCE_AUDIO="$DEFAULT_SOURCE"
fi
export SOURCE_AUDIO="${SOURCE_AUDIO:-$A095_ROOT/work/inputs/source_male_4s.wav}"
export AR_TARGET_AUDIO="${AR_TARGET_AUDIO:-$A095_ROOT/platform/service/assets/ar_reference_female_4s.wav}"
export OUTPUT_DIR="$OUTDIR"
export PROJECTION_PRESET="${PROJECTION_PRESET:-smooth21}"
export DIFFUSION_STEPS="${DIFFUSION_STEPS:-30}"
export COMPILE=false

"$A095_ROOT/work/scripts/monitor_resources.sh" "$OUTDIR/resources.csv" &
MON_PID=$!

set +e
/usr/bin/time -v bash run.sh 2>&1 | tee "$OUTDIR/run.log"
STATUS=${PIPESTATUS[0]}
set -e

wait "$MON_PID" 2>/dev/null || true
echo "RUN_STATUS=$STATUS" | tee -a "$OUTDIR/run.log"
exit "$STATUS"
