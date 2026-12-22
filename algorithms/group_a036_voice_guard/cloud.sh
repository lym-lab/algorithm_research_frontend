# Run with bash from any directory. No root access or public API listener required.
set -euo pipefail
cd "$(dirname "$0")/../.."
method=algorithms/group_a036_voice_guard
python_bin=${A036_PYTHON:-python3}
env_dir=${A036_VENV:-.venv}
py="$env_dir/bin/python"
port=${A036_PORT:-8020}
device=${A036_DEVICE:-cpu}
variant=${A036_TORCH:-cpu}
bundle=${A036_BUNDLE:-VoiceGuard-A036.zip}
threads=${A036_THREADS:-2}
source_dir=${A036_SOURCE:-.local-a036/Voice-Guard}
case "$device" in
  cpu) ;;
  cuda) if [[ -z ${A036_TORCH:-} ]]; then variant=cu124; fi ;;
  *) echo 'A036_DEVICE must be cpu or cuda' >&2; exit 2 ;;
esac
if [[ ! $port =~ ^[1-9][0-9]{0,4}$ ]] || ((port > 65535)); then echo 'Invalid A036_PORT' >&2; exit 2; fi
case "${1:-help}" in
  setup)
    case "$device:$variant" in
      cpu:cpu|cuda:cu118|cuda:cu121|cuda:cu124) ;;
      *) echo 'Choose cpu:cpu or cuda with cu118, cu121 or cu124' >&2; exit 2 ;;
    esac
    "$python_bin" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else "Choose Python 3.10, 3.11 or 3.12")'
    if [[ ! -x $py ]]; then "$python_bin" -m venv "$env_dir"; fi
    "$py" -m pip install --upgrade pip
    "$py" -m pip install --index-url "https://download.pytorch.org/whl/$variant" \
      "torch==2.5.1+$variant" "torchaudio==2.5.1+$variant"
    "$py" -m pip install -r "$method/requirements.txt"
    "$py" -m pip check
    "$py" -c 'import torch,torchaudio; print("torch",torch.__version__,"torchaudio",torchaudio.__version__,"CUDA runtime",torch.version.cuda,"GPU visible",torch.cuda.is_available())'
    ;;
  run)
    args=(--device "$device" --port "$port" --threads "$threads" --bundle "$bundle")
    if [[ -n ${A036_SOURCE:-} ]]; then args+=(--source "$source_dir"); fi
    exec "$py" -u "$method/local.py" "${args[@]}"
    ;;
  check)
    base="http://127.0.0.1:$port"
    curl -fsS --max-time 10 "$base/health"
    echo
    exec "$py" "$source_dir/tools/verify_platform_api.py" --base "$base" \
      --audio public/samples/group_a036_voice_guard/input.wav --native-upload --method vg-fast \
      --out outputs/cloud-check
    ;;
  *) echo 'Usage: bash algorithms/group_a036_voice_guard/cloud.sh setup|run|check' >&2; exit 2 ;;
esac
