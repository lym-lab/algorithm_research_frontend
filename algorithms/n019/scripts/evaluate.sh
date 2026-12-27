#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT"
system=${1:?usage: evaluate.sh DU-orig-nt run_id}
tag=${2:?missing run_id}
[[ $system =~ ^DU-(orig|pred|nt|ecapa)-(nt|ecapa)$ && $tag =~ ^[a-zA-Z0-9_]+$ ]] || exit 2
export N019_DATA_SUFFIX="_${system//-/_}_$tag"
SUFFIX=$N019_DATA_SUFFIX
VPC_ROOT=$N019_VPC_DATA
OUT="$N019_OFFICIAL_RUNS/$system/$tag"
export N019_EVPC_OUT="$OUT/evpc" N019_S_EVAL_OUT="$OUT/evpc_s"
export N019_WNT_S_OUT="$OUT/wnt_train" N019_WNT_OUT="$OUT/wnt"
export N019_WNT_S_EPOCHS=10 N019_WNT_S_TOTAL_BATCH=16
export N019_WNT_S_MODEL="$N019_WNT_S_OUT/model" N019_WNT_ATTACKS="I L S"
export N019_WHISPER_SMALL_PATH="${N019_WHISPER_SMALL_PATH:-$N019_OFFICIAL_MODELS/whisper-small}"
ASR_DATASET="libri_test_asr$SUFFIX"
WAV_SCP="$VPC_ROOT/libri_test$SUFFIX/wav.scp"
test "$(wc -l < "$WAV_SCP")" = 1934
test "$(wc -l < "$VPC_ROOT/train-clean-360$SUFFIX/wav.scp")" = 104014
mkdir -p "$OUT/mos"
python - "$ROOT/vendor/Voice-Privacy-Challenge-2024" "$VPC_ROOT" \
  "$ASR_DATASET" "$SUFFIX" <<'PY'
import sys
from pathlib import Path

vendor, vpc_root, output_name, suffix = sys.argv[1:]
sys.path.insert(0, vendor)
from utils.prepare_results_in_kaldi_format import combine_asr_data

vpc_root = Path(vpc_root)
combine_asr_data(
    [
        vpc_root / f"libri_test_trials_f{suffix}",
        vpc_root / f"libri_test_trials_m{suffix}",
    ],
    vpc_root / output_name,
)
PY
test "$(wc -l < "$VPC_ROOT/$ASR_DATASET/wav.scp")" = 1496
test "$(wc -l < "$VPC_ROOT/$ASR_DATASET/text")" = 1496


python -m n019.wer_eval_vpc --vpc-data-root "$VPC_ROOT" --dataset "$ASR_DATASET" \
  --model "$N019_OFFICIAL_MODELS/vpc/exp/asr_n019_local" --device cuda --expected-count 1496 --out "$OUT/WER.json"
mos=(--wav-scp "$WAV_SCP" --vpc-data-root "$VPC_ROOT" --device cuda)
python -m n019.eval_mos --backend utmos "${mos[@]}" --code-source "$ROOT/vendor/UTMOS22-demo" \
  --checkpoint "$N019_OFFICIAL_MODELS/mos/UTMOS22-mirror/model.ckpt" --out "$OUT/mos/UTMOS.json"
python -m n019.eval_mos --backend whisqa "${mos[@]}" --code-source "$ROOT/vendor/WhiSQA" \
  --checkpoint "$N019_OFFICIAL_MODELS/mos/WhiSQA_single_head.pt" --out "$OUT/mos/WhiSQA.json"
bash scripts/evpc_il.sh
bash scripts/evpc_s.sh
bash scripts/train_wnt_s.sh
bash scripts/wnt.sh
python -m n019.assemble_paper_metrics --system "$system" --evpc "$N019_EVPC_OUT/evpc_metrics.json" \
  --s-eval "$N019_S_EVAL_OUT/s_metrics.json" --wnt-summary "$N019_WNT_OUT/summary.json" \
  --wer-json "$OUT/WER.json" --utmos "$OUT/mos/UTMOS.json" --whisqa "$OUT/mos/WhiSQA.json" --out "$OUT/nine.json"
python - "$OUT" <<'PY'
import json, math, sys
from pathlib import Path
root = Path(sys.argv[1])
result = json.loads((root/'nine.json').read_text())
if result['missing'] or len(result['values']) != 9 or not all(map(math.isfinite,result['values'].values())):
    raise SystemExit('Incomplete or nonfinite metrics')
for name in ('UTMOS','WhiSQA'):
    if json.loads((root/'mos'/(name+'.json')).read_text())['count'] != 1934:
        raise SystemExit('Incomplete '+name)
print(result['values'])
PY

python -m n019.compare_paper --system "$system" --paper-table configs/paper_table1.json \
  --metrics "$OUT/nine.json" --out-json "$OUT/comparison.json" --out-md "$OUT/comparison.md"
