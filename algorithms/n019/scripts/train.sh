#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT"
stage=${1:?duration or vocoder}
kind=${2:?pred, nt or ecapa}
train="$N019_OFFICIAL_DATA/train"
runs="$N019_OFFICIAL_RUNS"
case "$kind" in
  pred) dim=0; embedding=none;;
  nt) dim=250; embedding=nt;;
  ecapa) dim=192; embedding=ecapa;;
  *) exit 2;;
esac
if [[ $stage == duration ]]; then
  args=()
  if ((dim)); then args+=(--embeddings "$train/ls100/$kind.npz"); fi
  python -m n019.duration --records "$train/ls100/unit_records.jsonl" "${args[@]}" \
    --speaker-dim "$dim" --embedding-kind "$embedding" --epochs 30 --batch-size 32 --lr 0.0003 \
    --workers 4 --device cuda --out "$runs/duration/$kind"
elif [[ $stage == vocoder && $kind != pred ]]; then
  ((N019_NPROC > 0 && 16 % N019_NPROC == 0)) || exit 2
  python -m torch.distributed.run --standalone --nproc_per_node="$N019_NPROC" -m n019.vocoder \
  --records "$train/tts/train.jsonl" --validation-records "$train/tts/dev.jsonl" \
  --embeddings "$train/tts/$kind.npz" --validation-embeddings "$train/tts/$kind.npz" --speaker-dim "$dim" \
  --segment-frames 28 --batch-size "$((16/N019_NPROC))" --lr 0.0002 --steps "${N019_STEPS:-400000}" --bf16 \
  --checkpoint-interval 1000 --generator-snapshot-interval 2000 --early-stop-patience 0 \
  --validation-interval "${N019_VALIDATION_INTERVAL:-5000}" --validation-limit 512 --selection-policy mel_l1 --workers 4 --device cuda --out "$runs/vocoder/$kind"

else
  exit 2
fi
name="${kind}_${stage}.pt"
source_file="$runs/$stage/$kind/$name"
test -s "$source_file"
mkdir -p "$runs/du"
cp "$source_file" "$runs/du/.$name.$$"
mv "$runs/du/.$name.$$" "$runs/du/$name"
echo "$runs/du/$name"
