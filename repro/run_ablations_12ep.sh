#!/usr/bin/env bash
set -euo pipefail

project=$(cd "$(dirname "$0")/.." && pwd)
cd "$project"
export PATH="/root/alignmark-env/bin:$PATH"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HOME="$project/cache/hf" TORCH_HOME="$project/cache/torch"
export HF_ENDPOINT=https://hf-mirror.com
python=/root/alignmark-env/bin/python
train=datasets/train/VCTK/train.txt
validation=datasets/train/VCTK/validation.txt
mkdir -p outputs/training logs
exec 9>outputs/training/schedule.lock
flock -n 9 || exit 0
echo "Waiting for prepared VCTK train and validation manifests."
until [[ -s "$train" && -s "$validation" ]]; do sleep 45; done
budget=outputs/ablation_12ep
mkdir -p "$budget/eval"
for database in "$project"/outputs/full/*.sqlite; do
    case "${database##*/}" in no_fusion*|no_vad*|no_pyramid*|retrained_full*) continue;; esac
    ln -sfn "$database" "$budget/eval/${database##*/}"
done
ln -sfn "$project/outputs/full/mos" "$budget/eval/mos"
for variant in no_fusion no_vad no_pyramid full; do
    key=$variant
    if [[ "$variant" == full ]]; then key=retrained_full; fi
    echo "Training $key on $(date -Iseconds)"
    "$python" -u repro/train.py --upstream upstream --train "$train" --validation "$validation" \
        --out "outputs/training/$key" --variant "$variant" --epochs 12 --batch 32 \
        >>"logs/train_12ep_$key.log" 2>&1
    bash repro/run_main.sh Ours "${key}_12ep" full --quality --variant "$variant" \
        --checkpoint "outputs/training/$key/best.pth" >>"logs/ablation_eval_12ep_$key.log" 2>&1
    ln -sfn "$project/outputs/full/${key}_12ep.sqlite" "$budget/eval/$key.sqlite"
    "$python" repro/report.py --input "$budget/eval" --output "$budget/tables"
done
