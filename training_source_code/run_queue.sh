#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if (( $# == 0 )); then
  IFS=, read -ra cards <<< "${CUDA_VISIBLE_DEVICES:-0,1,2}"
else
  cards=("$@")
fi
if (( ${#cards[@]} != 3 )) || [[ $(printf '%s\n' "${cards[@]}" | sort -u | wc -l) != 3 ]]; then
  echo "Usage: bash run_queue.sh 0 1 2" >&2
  exit 2
fi
id=${RUN_ID:-xattnmark-73k}
[[ $id =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || exit 2
dir="runs/$id"
mkdir -p "$dir" returns dataset
exec 9>"$dir/.lock"
flock -n 9 || { echo "Already running: $dir"; exit 1; }
sha256sum -c --quiet SHA256SUMS
if [[ -f $dir/source.sha256 ]]; then
  cmp "$dir/source.sha256" SHA256SUMS
else
  cp SHA256SUMS "$dir/source.sha256"
fi
for name in bank.npy mixed.npy; do
  if [[ ! -f dataset/$name ]]; then
    [[ -f ../dataset/$name ]] || { echo "Missing ../dataset/$name"; exit 1; }
    ln -s "../../dataset/$name" "dataset/$name"
  fi
done
if [[ ! -d weights ]]; then
  [[ -d ../weights ]] || { echo "Missing ../weights"; exit 1; }
  ln -s ../weights weights
fi
envdir="$PWD/../.offline"
[[ -d .offline ]] && envdir="$PWD/.offline"
export PYTHONPATH="$PWD:$envdir${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$PWD/../.bin:$PATH"
export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${cards[*]}")"
export PYTHONNOUSERSITE=1 PIP_NO_INDEX=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
if ! command -v ffmpeg >/dev/null; then
  mkdir -p .bin
  exe="$(python -c 'from pathlib import Path; import imageio_ffmpeg; print(next((Path(imageio_ffmpeg.__file__).parent/"binaries").glob("ffmpeg-linux-x86_64*")))')"
  chmod +x "$exe"
  ln -sf "$exe" .bin/ffmpeg
  export PATH="$PWD/.bin:$PATH"
fi
python scripts/prepare_validation.py dataset/mixed.npy dataset/mixed_paper.npy
nohup python -u -m xattnmark.controller "$dir" </dev/null >>"$dir/queue.log" 2>&1 &
pid=$!
echo "$pid" > "$dir/queue.pid"
echo "PID=$pid DIR=$dir"
echo "tail -F $dir/queue.log $dir/preflight.log $dir/{full,no_temporal,no_gamma}.log"
echo "Reports: $PWD/returns/$id-*.tar.gz"
