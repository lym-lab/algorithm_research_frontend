#!/usr/bin/env bash
# Run from the repository root on Ubuntu 22.04 / Python 3.10 / NVIDIA.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -c 'import sys, platform; assert platform.system() == "Linux" and platform.machine() == "x86_64", "Run on the Linux x86_64 GPU server"; assert sys.version_info[:2] == (3, 10), "Use Python 3.10 on the Ubuntu server"'
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade 'pip==24.3.1'
.venv/bin/python -m pip install 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cu121
.venv/bin/python -m pip install -r requirements-runtime.txt
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
.venv/bin/python -m unittest discover -s tests -v
echo BOOTSTRAP_OK
