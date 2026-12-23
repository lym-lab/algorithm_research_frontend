#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${USE_EXISTING_PYTHON:-0} == 1 ]]; then
    python_bin=$(command -v python3)
elif [[ -s runs/training-python ]]; then
    read -r python_bin < runs/training-python
elif [[ -f .venv/bin/activate ]]; then
    source .venv/bin/activate
    python_bin=$(command -v python)
else
    python_bin=$(command -v python3)
fi
[[ -x "$python_bin" ]] || { echo "Missing $python_bin. Rerun setup_huawei_t4.sh." >&2; exit 1; }
echo "Training with $python_bin"
output=${OUTPUT:-runs/t4}
mkdir -p "$output"
args=(--config configs/huawei_t4.yaml --device cuda --output "$output")
if [[ ${1:-} == --resume ]]; then
    shift
    checkpoint=${RESUME_FROM:-$output/last.pt}
    [[ -f "$checkpoint" ]] || { echo "Missing $checkpoint" >&2; exit 1; }
    args+=(--resume "$checkpoint")
elif [[ -f "$output/last.pt" ]]; then
    echo "Use --resume or change OUTPUT" >&2
    exit 1
fi
nohup "$python_bin" -u scripts/train.py "${args[@]}" "$@" >>"$output/train.log" 2>&1 </dev/null &
pid=$!
echo "$pid" >"$output/train.pid"
printf 'PID %s (%s/train.pid)\ntail -f %q\n' "$pid" "$output" "$output/train.log"
