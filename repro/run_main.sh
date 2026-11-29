#!/usr/bin/env bash
set -euo pipefail

project=$(cd "$(dirname "$0")/.." && pwd)
cd "$project"
py=/root/alignmark-env/bin/python
export PATH="/root/alignmark-env/bin:$PATH"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export HF_HOME="$project/cache/hf"
export HF_ENDPOINT="https://hf-mirror.com"
export TORCH_HOME="$project/cache/torch"
mkdir -p "$HF_HOME" "$TORCH_HOME" outputs/main logs

method=$1
output_key=$2
shift 2
mode=$1
shift
case "$mode" in
    smoke) manifest=(outputs/smoke/gpu_manifest.json); extra=(--limit 5) ;;
    full)
        manifest=(datasets/eval/VCTK/manifest.json datasets/eval/LibriSpeech/manifest.json datasets/eval/LJSpeech/manifest.json)
        extra=()
        ;;
    *) exit 2 ;;
esac

for input in "${manifest[@]}"; do
    until [[ -s "$input" ]]; do sleep 15; done
done
if [[ "$mode" == full ]]; then
    "$py" - "${manifest[@]}" <<'PY'
import json
from pathlib import Path
import sys
for filename in sys.argv[1:]:
    rows = json.loads(Path(filename).read_text())
    if len(rows) != 200 or any(not Path(row["path"]).is_file() for row in rows):
        raise SystemExit(f"Incomplete 200-clip corpus: {filename}")
PY
fi

case "$method" in
    Ours) required=(upstream/AlignMark/weight.pth upstream/AlignMark/speechtokenizer/pretrained_model/SpeechTokenizer.pt) ;;
    WavMark) required=(upstream/WavMarkWeights/*.model.pkl) ;;
    AudioSeal) required=(upstream/AudioSeal/generator_base.pth upstream/AudioSeal/detector_base.pth) ;;
    VoiceMark) required=(upstream/VoiceMark/voicemark.pth) ;;
    WMCodec) required=(upstream/WMCodecWeights/g_00150000) ;;
    TimbreWM) required=(upstream/TimbreWeights/checkpoint_10bit.pth.tar) ;;
    *) exit 2 ;;
esac
for input in "${required[@]}"; do
    # WavMark's advertised filename is discovered only after its download.
    until compgen -G "$input" >/dev/null; do sleep 15; done
done

if [[ "$mode" == full ]]; then
    available=$(df -P "$project" | awk 'NR==2 {print $4}')
    if (( available < 6 * 1024 * 1024 )); then
        echo "Data disk has less than 6 GiB available before full evaluation."
        exit 28
    fi
fi

command=("$py" -u repro/evaluate.py --upstream upstream --manifest "${manifest[@]}")
command+=(--method "$method" --output "outputs/$mode/$output_key.sqlite")
flock "outputs/$mode/$output_key.lock" "${command[@]}" "${extra[@]}" "$@"
