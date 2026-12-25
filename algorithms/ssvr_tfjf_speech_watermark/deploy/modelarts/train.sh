# ---------------------------------------------------------------------------
# 华为云 ModelArts「训练作业」配置（可选：把训练放到后台作业跑）
#
# 用法：
#   1. 把整个项目打包上传到 OBS：  obsutil cp -r ssvr_tfjf_watermark obs://<bucket>/code/
#   2. 控制台 → ModelArts → AI 开发平台 → 训练作业 → 新建作业
#      - 代码来源：OBS，选择上面的 code/ 目录
#      - 资源规格：GPU（先在结算页确认代金券可抵扣该机型）
#      - 启动文件： train.sh
#      - 超时：24h（本项目实际 5~15 分钟）
#   3. 或用 ModelArts SDK / 华为云 CLI 直接创建（见下方注释）
#
#   # 华为云 CLI 示例：
#   hwcloud modelarts create-training-job \
#       --name ssvr-watermark-train \
#       --source_code S3_OBS \
#       --source_code_location obs://<bucket>/code/ \
#       --nfs_path obs://<bucket>/nfs/ \
#       --resource_spec json://<resource_spec.json> \
#       --start_command "bash train.sh" \
#       --hyperparameter batch_size=64,epochs=40
# ---------------------------------------------------------------------------

# train.sh —— ModelArts 训练作业的启动脚本
set -euo pipefail

REPO="${REPO:-$HOME}"
PIP_INDEX="https://repo.huaweicloud.com/repository/pypi/simple/"

echo "=== ModelArts 训练作业启动 $(date) ==="
nvidia-smi || true

cd "$REPO/ssvr_tfjf_watermark" 2>/dev/null || cd "$REPO"

pip install -q -i "$PIP_INDEX" --trusted-host repo.huaweicloud.com -r requirements.txt

# OBS 上的数据（可选）
if command -v obsutil >/dev/null 2>&1 && [ -n "${OBS_BUCKET:-}" ]; then
    obsutil cp "obs://${OBS_BUCKET}/data/" data/ -r -f || true
fi

python scripts/train_detector.py \
    --manifest data/thchs30/manifest.txt \
    --num-utts "${NUM_UTTS:-40}" \
    --j "${J:-8}" \
    --d "${D:-0.3}" \
    --epochs "${EPOCHS:-40}" \
    --out models/detector.pt

# 结果回传 OBS
if command -v obsutil >/dev/null 2>&1 && [ -n "${OBS_BUCKET:-}" ]; then
    obsutil cp models/ "obs://${OBS_BUCKET}/models/" -r -f || true
    obsutil cp results/ "obs://${OBS_BUCKET}/results/" -r -f || true
fi

echo "=== 训练完成 $(date) ==="
