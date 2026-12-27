#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT"
scenario=${1:?usage: batch.sh DU-orig-nt run_id libri_test}
tag=${2:?missing run_id}
part=${3:?libri_test or train-clean-360}
[[ $scenario =~ ^DU-(orig|pred|nt|ecapa)-(nt|ecapa)$ && $tag =~ ^[a-zA-Z0-9_]+$ ]] || exit 2
IFS=- read -r _ rhythm voice <<< "$scenario"
case "$part" in
  libri_test) count=1934; sets=(libri_test libri_test_enrolls libri_test_trials_f libri_test_trials_m);;
  train-clean-360) count=104014; sets=(train-clean-360);;
  *) exit 2;;
esac
declare -A banks=([nt]="$N019_DU_ASSETS/nt_target_bank.npz" [ecapa]="$N019_DU_ASSETS/ecapa_target_bank.npz")
declare -A durations=([pred]=pred_duration.pt [nt]=nt_duration.pt [ecapa]=ecapa_duration.pt)
extra=()
if [[ $rhythm != orig ]]; then
  extra+=(--duration-model "$N019_DU_ASSETS/${durations[$rhythm]}")
  if [[ $rhythm != pred ]]; then
    extra+=(--duration-embeddings "${banks[$rhythm]}")
  fi
fi
inputs="$N019_OFFICIAL_DATA/$part"
out="$N019_OFFICIAL_RUNS/$scenario/$tag/$part"
python -m n019.anonymize --source-manifest "$inputs/source.jsonl" --unit-records "$inputs/units/unit_records.jsonl" \
  --target-map "$inputs/targets.jsonl" --vocoder "$N019_DU_ASSETS/${voice}_vocoder.pt" --vocoder-type "$voice" \
  --vocoder-embeddings "${banks[$voice]}" --duration-mode "$rhythm" \
  "${extra[@]}" --out-dir "$out" --device "${N019_DEVICE:-cuda}" --resume
test "$(wc -l < "$out/anon.jsonl")" = "$count"
args=()
for dataset in "${sets[@]}"; do args+=(--dataset-name "$dataset"); done
python -m n019.export_vpc_anon --vpc-data-dir "$N019_VPC_DATA" --anon-manifest "$out/anon.jsonl" \
  --suffix "_${scenario//-/_}_$tag" "${args[@]}"
