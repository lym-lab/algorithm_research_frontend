#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 华为云 ModelArts 开发环境（Notebook / AI 开发者）初始化脚本
#
# 在 ModelArts 的 JupyterLab 终端里执行：
#     bash deploy/modelarts/setup.sh
#
# 说明：
#   * 使用华为云 PyPI 镜像，依赖下载快
#   * PESQ 需要编译，ModelArts 镜像已带 gcc，可直接装
#   * 若从 OBS 拉数据/模型，请先配置好 OBS 的 AK/SK 环境变量
# ---------------------------------------------------------------------------
set -euo pipefail

REPO="${REPO:-$(pwd)}"
PIP_INDEX="${PIP_INDEX:-https://repo.huaweicloud.com/repository/pypi/simple/}"

echo "==> 1/4 环境信息"
python -V
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "(无 GPU)"

echo "==> 2/4 安装依赖"
pip install -q --upgrade pip -i "$PIP_INDEX" --trusted-host repo.huaweicloud.com
pip install -q -i "$PIP_INDEX" --trusted-host repo.huaweicloud.com -r "$REPO/requirements.txt"

echo "==> 3/4 从 OBS 拉取数据与模型（可选）"
if command -v obsutil >/dev/null 2>&1; then
    if [ -n "${OBS_BUCKET:-}" ]; then
        obsutil cp "obs://${OBS_BUCKET}/data/" "$REPO/data/" -r -f || true
        obsutil cp "obs://${OBS_BUCKET}/models/" "$REPO/models/" -r -f || true
    else
        echo "未设置 OBS_BUCKET，跳过。"
    fi
else
    echo "未安装 obsutil；如需从 OBS 拉取：pip install obsutil"
fi

echo "==> 4/4 自检"
python "$REPO/tests/smoke_test.py"

cat <<'EOF'

环境就绪 ✅
  训练判决层 : python scripts/train_detector.py --manifest data/thchs30/manifest.txt --num-utts 40 --out models/detector.pt
  复现实验表 : python scripts/run_experiments.py --manifest data/thchs30/manifest.txt --num-utts 20 --out results
  真实场景   : python scripts/run_case_study.py --manifest data/thchs30/manifest.txt --num-utts 10 --out results

提示：ModelArts 开发环境按小时计费，训练完成后请在控制台「停止」开发环境。

EOF
