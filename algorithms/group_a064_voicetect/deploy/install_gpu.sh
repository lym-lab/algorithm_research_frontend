#!/usr/bin/env bash
# 在 GPU 机（ecs-f95a / 192.168.0.70）上以 root 执行：
#   bash /opt/voicetect/app/deploy/install_gpu.sh
# 前置：service 目录已上传为 /opt/voicetect/app，venv（已装 torch 2.3.1+cu121）在 /opt/voicetect/venv
set -euo pipefail

APP=/opt/voicetect/app
VENV=/opt/voicetect/venv
RESULTS=/opt/voicetect/results

[ -d "$APP" ] || { echo "缺少 $APP：先把 service 目录上传到这里"; exit 1; }
[ -x "$VENV/bin/python" ] || { echo "缺少 venv：$VENV"; exit 1; }

echo "== 1/6 安装依赖（torch 已存在会被跳过）=="
"$VENV/bin/pip" install -q -r "$APP/requirements.txt"
"$VENV/bin/python" - <<'PYEOF'
from importlib.metadata import version
import torch, torchcrepe, fastapi, soundfile, numpy
print("torch", torch.__version__, "| cuda可用", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("numpy", numpy.__version__, "| torchcrepe", version("torchcrepe"),
      "| fastapi", fastapi.__version__, "| soundfile", soundfile.__version__)
PYEOF

echo "== 2/6 结果目录 =="
mkdir -p "$RESULTS"
chmod 750 "$RESULTS"

echo "== 3/6 写 .env =="
cat > "$APP/.env" <<'ENVEOF'
DEVICE=cuda
RESULTS_DIR=/opt/voicetect/results
MAX_UPLOAD_MB=20
MAX_AUDIO_SEC=30
MAX_ITERS=300
QUEUE_TIMEOUT_SEC=600
RESULT_TTL_HOURS=24
PUBLIC_BASE_URL=
PUBLIC_PATH_PREFIX=/api
ALLOW_ORIGINS=*
ENVEOF

echo "== 4/6 安装并启动 systemd 服务 =="
install -m 644 "$APP/deploy/voicetect.service" /etc/systemd/system/voicetect.service
systemctl daemon-reload
systemctl enable voicetect >/dev/null 2>&1 || true
systemctl restart voicetect

echo "== 5/6 等待健康检查（冷启动要加载 torch + 预热 CREPE，约 80s）=="
ok=0
for _ in $(seq 1 80); do
  if curl -fsS http://127.0.0.1:8000/health -o /tmp/vt_health.json 2>/dev/null; then ok=1; break; fi
  sleep 3
done
if [ "$ok" = 1 ]; then
  echo "健康检查通过："
  cat /tmp/vt_health.json
  echo
else
  echo "健康检查失败，最近 40 行日志："
  journalctl -u voicetect -n 40 --no-pager
  exit 1
fi

echo "== 6/6 真实推理一次（10 迭代，约 30s）=="
curl -sS -X POST http://127.0.0.1:8000/process \
  -F "input_audio=@$APP/samples/input.wav" \
  -F 'parameters={"epsilon_255":8,"iters":10,"lambda_stft":0.2}' \
  -o /tmp/vt_resp.json -w "HTTP %{http_code}  耗时 %{time_total}s\n"
head -c 1600 /tmp/vt_resp.json
echo
echo "完成。结果目录：$RESULTS"
