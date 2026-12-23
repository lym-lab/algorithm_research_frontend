#!/usr/bin/env bash
# Download LibriSpeech dev-clean (openslr/librispeech_asr) and SPEAKERS.TXT
# from hf-mirror, then verify sizes and sha256.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK_DIR="${A095_WORK_DIR:-$PROJECT_ROOT/work/experiments}"
DEST_DIR="$WORK_DIR/downloads"
META_DIR="$WORK_DIR/metadata"
MIRROR="${HF_MIRROR:-https://hf-mirror.com}"

PARQUET="$DEST_DIR/librispeech-validation-clean.parquet"
PARQUET_URL="$MIRROR/datasets/openslr/librispeech_asr/resolve/main/all/validation.clean/0000.parquet"
PARQUET_SIZE=341833540
PARQUET_SHA256=c816e936fed8b83d5e3de28795bff1bcd3b46b3f1a5815bad4395d20186a9770

SPEAKERS="$META_DIR/SPEAKERS.TXT"
SPEAKERS_URL="$MIRROR/datasets/s3prl/librispeech_metadata/resolve/main/SPEAKERS.TXT"
SPEAKERS_SIZE=125034
SPEAKERS_SHA256=3350f093382f8baa1d589c9f5a5cee8ec3705e656f521d6eafbaa31a5fcd8f76

mkdir -p "$DEST_DIR" "$META_DIR"

download() {
    local url="$1" out="$2" size="$3" sha="$4"
    if [[ -s "$out" ]] && [[ "$(stat -c%s "$out")" -eq "$size" ]]; then
        echo "already complete: $out"
    else
        echo "downloading $url"
        curl -L --fail --retry 5 --max-time 7200 -C - -o "$out" "$url"
    fi
    local actual_size actual_sha
    actual_size=$(stat -c%s "$out")
    actual_sha=$(sha256sum "$out" | cut -d' ' -f1)
    echo "size=$actual_size expected=$size"
    echo "sha256=$actual_sha"
    [[ "$actual_size" -eq "$size" ]]
    [[ "$actual_sha" == "$sha" ]]
}

download "$PARQUET_URL" "$PARQUET" "$PARQUET_SIZE" "$PARQUET_SHA256"
download "$SPEAKERS_URL" "$SPEAKERS" "$SPEAKERS_SIZE" "$SPEAKERS_SHA256"

echo "LibriSpeech dev-clean parquet OK -> $PARQUET"
echo "SPEAKERS.TXT OK -> $SPEAKERS"
