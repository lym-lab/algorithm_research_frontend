#!/usr/bin/env bash
# 在门面机（ecs-9810 / 119.3.178.132）上以 root 执行：
#   bash /tmp/install_gate.sh
# 前置：前端 dist 已解压到 /var/www/platform，nginx 配置已放到 /tmp/voicetect.nginx.conf
set -euo pipefail

SITE=/etc/nginx/sites-available/voicetect
CONF=/tmp/voicetect.nginx.conf

[ -f "$CONF" ] || { echo "缺少 $CONF"; exit 1; }
[ -f /var/www/platform/index.html ] || { echo "缺少 /var/www/platform/index.html：先解压前端 dist"; exit 1; }

echo "== 1/4 目录 =="
mkdir -p /var/www/platform /var/www/results
chmod -R 755 /var/www/platform
chmod 755 /var/www/results

echo "== 2/4 安装站点（并移除发行版默认站点，避免抢 default_server）=="
install -m 644 "$CONF" "$SITE"
ln -sf "$SITE" /etc/nginx/sites-enabled/voicetect
rm -f /etc/nginx/sites-enabled/default

echo "== 3/4 配置检查 =="
nginx -t

echo "== 4/4 重载 =="
systemctl reload nginx
echo "生效的站点关键行："
grep -E 'listen|server_name|root |proxy_pass' "$SITE"
echo
echo "本机自测："
curl -sS -o /dev/null -w "首页 HTTP %{http_code}\n" http://127.0.0.1/
curl -sS -w "\n/api/health HTTP %{http_code}\n" http://127.0.0.1/api/health
