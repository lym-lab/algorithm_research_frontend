#!/usr/bin/env bash
# Download openai/whisper-small.en from hf-mirror (huggingface.co is unreachable here).
# Ranged parallel download works around the ~0.5 MB/s per-connection limit.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${1:-$PROJECT_ROOT/work/experiments/models/whisper-small.en}"
MIRROR="${HF_MIRROR:-https://hf-mirror.com}"
REPO="openai/whisper-small.en"
PARTS="${PARTS:-8}"
TOTAL=966992008
EXPECTED_SHA256=6014ac49b506df900f66f4aca6b0801eed7245594ace97bcaf73e0ae5b863066

mkdir -p "$DEST"
cd "$DEST"

# Small metadata/tokenizer files.
for f in config.json generation_config.json preprocessor_config.json tokenizer.json tokenizer_config.json \
         special_tokens_map.json added_tokens.json merges.txt normalizer.json vocab.json; do
    if [[ ! -s "$f" ]]; then
        curl -sL --fail --retry 5 -o "$f" "$MIRROR/$REPO/resolve/main/$f"
    fi
done

if [[ ! -s model.safetensors ]] || [[ "$(stat -c%s model.safetensors)" -ne "$TOTAL" ]]; then
    chunk=$(( (TOTAL + PARTS - 1) / PARTS ))
    rm -f .part.*
    for i in $(seq 0 $((PARTS - 1))); do
        start=$(( i * chunk ))
        end=$(( start + chunk - 1 ))
        [[ $end -ge $TOTAL ]] && end=$((TOTAL - 1))
        curl -sL --fail --retry 5 --max-time 3600 -r "$start-$end" \
            -o ".part.$(printf '%02d' "$i")" "$MIRROR/$REPO/resolve/main/model.safetensors" &
    done
    wait
    cat .part.* > model.safetensors
    rm -f .part.*
fi

actual_size=$(stat -c%s model.safetensors)
actual_sha=$(sha256sum model.safetensors | cut -d' ' -f1)
echo "size=$actual_size expected=$TOTAL"
echo "sha256=$actual_sha"
[[ "$actual_size" -eq "$TOTAL" ]]
[[ "$actual_sha" == "$EXPECTED_SHA256" ]]
echo "whisper-small.en OK -> $DEST"
