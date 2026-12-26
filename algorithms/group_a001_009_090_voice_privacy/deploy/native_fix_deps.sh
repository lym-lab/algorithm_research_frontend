#!/usr/bin/env bash
# 补齐 --no-deps 安装漏掉的传递依赖：用 `pip check` 找出缺口，逐个装上，最多迭代 4 轮。
set -uo pipefail
cd "$(dirname "$0")/.."
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
PIP="python3 -m pip install --no-cache-dir --no-deps --retries 10 --timeout 120"

for round in 1 2 3 4; do
  echo "==> round $round"
  missing=$(python3 -m pip check 2>/dev/null | sed -n 's/^\([A-Za-z0-9_.-]*\) [0-9][^ ]* is not installed.*/\1/p' | sort -u | tr '\n' ' ')
  [ -z "$missing" ] && { echo "   无缺口"; break; }
  echo "   缺: $missing"
  for p in $missing; do
    $PIP "$p" >/dev/null 2>&1 && echo "   ok $p" || echo "   FAIL $p"
  done
done

echo "==> 最后自检"
python3 - <<'PY'
import importlib
for m in ["torch","torchaudio","numpy","scipy","librosa","soundfile","transformers",
          "onnx","onnxruntime","onnx2torch","speechbrain","fastapi","uvicorn","cv2x"]:
    if m == "cv2x":
        continue
    try:
        importlib.import_module(m); print("ok  ", m)
    except Exception as e:
        print("MISS", m, type(e).__name__, e)
PY
