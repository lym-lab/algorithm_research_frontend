#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT"
: "${VIRTUAL_ENV:?请先激活训练虚拟环境}"
mkdir -p vendor
work=$(mktemp -d "$ROOT/vendor/fairseq-build.XXXXXX")
url=https://files.pythonhosted.org/packages/30/36/db42846570f479ac859be3b48d8b47f2ae9b0b9c77487a512f2f2ecbcb6b/fairseq-0.12.2.tar.gz
if [[ -n ${1:-} ]]; then
  cp "$1" "$work/source.tar.gz"
else
  curl -fL --retry 3 "$url" -o "$work/source.tar.gz"
fi
(cd "$work" && echo "34f1b18426bf3844714534162f065ab733e049597476daa35fffb4d06a92b524  source.tar.gz" | sha256sum -c -)
tar -xzf "$work/source.tar.gz" -C "$work"
src="$work/fairseq-0.12.2"
python scripts/patch_fairseq_sdist.py --setup "$src/setup.py"
python scripts/patch_fairseq_py311.py --tree "$src/fairseq"
python -m pip install 'setuptools>=68,<70' 'Cython<3' 'wheel<0.46'
env -u CUDA_HOME python -m pip install --no-build-isolation --no-deps "$src"
python -m pip check
python -c 'import fairseq; print(fairseq.__version__)'
