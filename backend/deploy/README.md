# 华为云部署

部署使用 Ubuntu 22.04、Python 3.10 虚拟环境、Node.js 22、npm 和 Nginx。安装系统包 `python3-venv libsndfile1 nginx`。从 Fork 克隆 `group_submission` 到 `/opt/algorithm_research_frontend`，用 `git rev-parse HEAD` 记录发布版本。创建 `.venv` 并安装 `backend/requirements.txt`，运行 `npm ci && npm run build`，将 `dist/` 内容部署至 `/var/www/watermark-group42/`。

创建系统用户及组 `watermark-api`（无需登录 shell），将 [systemd 模板](watermark-api.service) 复制到 `/etc/systemd/system/watermark-api.service`，用该用户实际的 UID/GID 替换 `API_UID` 和 `API_GID`。运行 `systemctl daemon-reload` 和 `systemctl enable --now watermark-api`。API 仅监听回环端口 8000。结果放在 512 MiB 临时文件系统中，服务重启后清除。运行期间的过期清理由 API 在后续处理请求时触发。

## HTTPS 与课程平台

先用 HTTP 所提供的 `/.well-known/acme-challenge/` 路由指向 `/var/www/watermark-acme`，以保留挑战通道。安装官方 Certbot 5.4+，例如在隔离虚拟环境 `/opt/watermark-certbot` 内由 PyPI 安装。当前实例使用以下命令签发短期公网 IP 证书：

```bash
/opt/watermark-certbot/bin/certbot certonly --preferred-profile shortlived \
  --webroot -w /var/www/watermark-acme --ip-address 159.138.20.89
```

将 [Nginx 配置](nginx.conf) 安装到 `/etc/nginx/sites-available/watermark-group42` 并在 `sites-enabled` 启用。证书签发后执行 `nginx -t` 并 reload，先检查 HTTPS 再启用 HTTP 308 跳转。ACME 路由始终使用 HTTP。以 systemd timer 每天两次运行 `/opt/watermark-certbot/bin/certbot renew --quiet`，用 [定时器](watermark-certbot-renew.timer) 和 [服务模板](watermark-certbot-renew.service) 配置。在 `/etc/letsencrypt/renewal-hooks/deploy/reload-nginx` 安装可执行 [reload 脚本](reload-nginx.sh)，并运行 `certbot renew --dry-run --run-deploy-hooks` 检查。

课程方法 JSON 使用绝对 HTTPS 地址，因此同一份配置可以从不同站点导入。公开 API 对非凭据请求返回 CORS，Nginx 只代理健康检查、处理和指定结果文件。公开样例也允许跨域下载。证书、私钥、云端运行配置与临时输出均由服务器本地管理。
