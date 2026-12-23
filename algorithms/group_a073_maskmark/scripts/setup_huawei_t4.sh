#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
nvidia-smi || echo "Cannot run nvidia-smi. Checking CUDA with PyTorch."
command -v ffmpeg >/dev/null || echo "FFmpeg missing. Install with: sudo apt-get update && sudo apt-get install -y ffmpeg"

has_cuda_torch() {
    "$1" -c 'import torch, sys; sys.exit(not (int(torch.__version__.split(".")[0]) >= 2 and torch.cuda.is_available()))' 2>/dev/null
}

if [[ ${USE_EXISTING_PYTHON:-0} == 1 ]] || { [[ ! -e .venv ]] && has_cuda_torch python3; }; then
    echo "Reusing active Python: $(command -v python3)"
else
    if [[ ! -f .venv/bin/activate ]]; then
        python3 -m venv .venv
    fi
    source .venv/bin/activate
    echo "Using project venv: $(command -v python3)"
    if ! has_cuda_torch python3; then
        python3 -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    fi
fi

python3 - <<'PY'
import sys
import torch
print("Python:", sys.executable, "PyTorch:", torch.__version__)
if int(torch.__version__.split(".")[0]) < 2:
    raise SystemExit("PyTorch >= 2.0 required.")
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable. Check NVIDIA driver and CUDA wheel.")
device = torch.cuda.get_device_name(0)
print(device, torch.ones(1, device="cuda"))
if "T4" not in device:
    print("Using this CUDA GPU instead of a T4. Adjust micro_batch_size to fit its memory.")
PY
# Keep vendor CUDA builds, including pre-release wheels, intact.
constraints=()
if python3 -c 'import torch, sys; sys.exit(tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 3))'; then
    # Older CUDA wheels use the NumPy 1.x ABI.
    constraint_file=$(mktemp)
    trap 'rm -f -- "$constraint_file"' EXIT
    echo 'numpy<2' > "$constraint_file"
    constraints=(-c "$constraint_file")
fi
sed '/^torch[><=]/d' requirements.txt | python3 -m pip install "${constraints[@]}" -r /dev/stdin
mkdir -p runs
python3 -c 'import sys; print(sys.executable)' > runs/training-python
echo "Next: bash scripts/download_vctk.sh"
