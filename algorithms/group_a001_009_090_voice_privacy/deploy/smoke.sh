#!/usr/bin/env bash
# 部署后自检：健康检查 + 两个模型各保护一次 + 下载受保护音频
# 用法： bash deploy/smoke.sh [http://<EIP>:8000]
set -euo pipefail

BASE="${1:-http://127.0.0.1:8000}"
SAMPLE="third_party/E2E-VGuard/data/examples/libritts_5339_1.wav"
fail=0

say() { printf "\n=== %s ===\n" "$1"; }

say "1. /health"
if ! curl -fsS "$BASE/health" | tee /tmp/health.json; then
  echo "!! /health 不通"; exit 1
fi
grep -q '"status":"ok"' /tmp/health.json && echo "OK status=ok" || { echo "!! status 不是 ok"; fail=1; }

say "2. /api/models"
curl -fsS "$BASE/api/models" | python3 -c "import json,sys; ms=json.load(sys.stdin); [print(m['slug'], m['sample_rate'], 'ready=', m.get('ready'), m['fingerprint']) for m in ms]"

say "3. a009（实时，几秒）"
curl -fsS -F "file=@$SAMPLE" -F "slug=a009" -F "noise_level=0.4" "$BASE/api/protect" \
  | tee /tmp/a009.json \
  | python3 -c "import json,sys; d=json.load(sys.stdin); print('snr', d['metrics']['snr_db'], 'stoi', d['metrics']['stoi'], 'rtc', d.get('rtc'), 'url', d['protected_url'])"

say "4. a001（GPU 上 20 步约 30 秒；CPU 上会慢很多）"
curl -fsS -F "file=@$SAMPLE" -F "slug=a001" -F "epochs=20" "$BASE/api/protect" \
  | tee /tmp/a001.json \
  | python3 -c "import json,sys; d=json.load(sys.stdin); print('snr', d['metrics']['snr_db'], 'stoi', d['metrics']['stoi'], 'url', d['protected_url'])"

say "5. 下载受保护音频"
url=$(python3 -c "import json;print(json.load(open('/tmp/a009.json'))['protected_url'])")
code=$(curl -s -o /tmp/out.wav -w '%{http_code}' "$BASE$url")
size=$(stat -c%s /tmp/out.wav 2>/dev/null || echo 0)
echo "HTTP $code, $size bytes"
[ "$code" = "200" ] && [ "$size" -gt 10000 ] || { echo "!! 下载失败"; fail=1; }

say "6. 页面"
code=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/")
echo "GET / -> $code"
[ "$code" = "200" ] || fail=1

echo
if [ "$fail" = "0" ]; then
  echo "SMOKE OK —— 验收三件套齐了：公网 URL / health 200 / 两个模型能跑"
else
  echo "SMOKE FAIL —— 见上面的 !! 行"
fi
exit "$fail"
