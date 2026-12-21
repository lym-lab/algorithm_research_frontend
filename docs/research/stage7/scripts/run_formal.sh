#!/usr/bin/env bash
set -u
root="$PWD"
work="$root/stage7-work"
out="$work/runs"
cd "$work/eval/algorithms/group_a046_discretewm" || exit 1
export PYTHONPATH="$work/member-a:$root/stage4-work/torchdeps:$work/pesq"
export DISCRETEWM_DEVICE=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
weight="$work/inputs/checkpoints/libritts_60min_stage2/stage2.pt"
sha="df42f51be7ccbcb67aa6ea80b9ae86dae6d609f399e54bf34d9adee0649e6129"
rev="3acd44666656dcbb31a2a67f042bea5dbe8c8d29"
common=(--config configs/stage6_formal_minimal.json --checkpoint "$weight" --checkpoint-role formal --checkpoint-sha256 "$sha" --model-revision "$rev")
run_one() {
  phase="$1"
  mode="$2"
  shift 2
  stem="$phase-$mode"
  export STAGE7_WORKER_LOG="$out/$stem.worker.jsonl"
  printf 'START %s %s\n' "$stem" "$(date -Iseconds)"
  timeout -k 5s 150s python -m experiments.stage7_independent "${common[@]}" --position-mode "$mode" "$@" --out "$out/$stem.csv" > "$out/$stem.log" 2>&1
  status=$?
  printf 'DONE %s exit=%s %s\n' "$stem" "$status" "$(date -Iseconds)"
  tail -12 "$out/$stem.log"
  return "$status"
}
for mode in fixed localized; do
  run_one clean32 "$mode" --condition clean || exit $?
done
for mode in fixed localized; do
  run_one robust32 "$mode" --condition gaussian --condition scale90 --condition mp3_64 || exit $?
done
for mode in fixed localized; do
  run_one clean8 "$mode" --payload-bits 8 --condition clean || exit $?
done
