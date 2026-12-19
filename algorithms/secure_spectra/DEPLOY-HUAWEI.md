# 华为云部署说明

本文记录 A006 组 SecureSpectra 的华为云 ECS 部署方式与当前演示状态。完整组内信息见[仓库根目录 README](../../README.md)。

## 1. 当前部署信息

- 华为云 ECS：Ubuntu 22.04，2 vCPU，4 GB RAM。
- 运行环境：Python、PyTorch CPU 版、FastAPI、Uvicorn。
- 进程管理：systemd 服务名 `a006`，模型服务只监听 `127.0.0.1:8000`。
- 反向代理：Nginx，对外提供 HTTP 80，并转发 `/health`、`/process`、`/files/*`。
- 演示地址：<http://121.36.84.193>。
- 健康检查：<http://121.36.84.193/health>，返回 `{"status":"ok","device":"cpu","method":"secure_spectra"}`。
- 推理接口：`POST http://121.36.84.193/process`，请求类型为 `multipart/form-data`，字段为 `audio`、`method_id`、`parameters`。

注意：当前演示地址只有 HTTP，443 端口未开放。如果前端页面通过 HTTPS 访问，浏览器会因混合内容拦截 `http://121.36.84.193/process`，此时请改用本地前端或 SSH 隧道联调。请勿随意重启或修改已运行的华为云服务。

## 2. 部署前提

- 建议 2 vCPU / 4 GB 内存起；镜像构建阶段可能需要更多内存与磁盘。
- 安全组入方向放行 SSH（建议仅自己的 IP）和 TCP 80；如需 HTTPS，再放行 443。无需对公网开放 8000。
- 安装 Python 3.12、pip，并准备本项目代码与权重文件。

## 3. 安装依赖与权重

在代码目录的 `algorithms/secure_spectra/` 下：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python download_weights.py
```

权重文件 `best_model_sign_libri.pt` 与 `best_model_verify_libri.pt` 必须位于
`SecureSpectra-main/libri_experiments/`。脚本会校验 SHA-256，校验失败不会启动服务。

## 4. systemd 服务示例

以下为当前部署所用方式的示例，实际路径按你的代码目录调整。不要把包含密码或 Token 的配置提交到仓库。

```ini
[Unit]
Description=A006 SecureSpectra API
After=network.target

[Service]
WorkingDirectory=/opt/a006/algorithms/secure_spectra
Environment=OUTPUT_DIR=/var/lib/a006/results
ExecStart=/opt/a006/algorithms/secure_spectra/.venv/bin/uvicorn service:app --host 127.0.0.1 --port 8000
Restart=unless-stopped
User=www-data

[Install]
WantedBy=multi-user.target
```

保存为 `/etc/systemd/system/a006.service` 后执行：

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now a006
sudo systemctl status a006
curl http://127.0.0.1:8000/health
```

## 5. Nginx 反向代理示例

```nginx
server {
    listen 80;
    server_name 121.36.84.193;

    location /health {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
    }
    location /process {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_read_timeout 300s;
        client_max_body_size 11m;
    }
    location /files/ {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
    }
}
```

修改配置后执行 `sudo nginx -t && sudo systemctl reload nginx`。服务已内置 CORS 允许所有来源，便于课程前端跨域访问。

## 6. 验证与排障

```bash
curl -fsS http://121.36.84.193/health
curl -X POST http://121.36.84.193/process \
  -F "audio=@public/samples/secure_spectra/original.wav;type=audio/wav" \
  -F "method_id=secure_spectra" \
  -F 'parameters={"mode":"sign"}'
sudo journalctl -u a006 -n 100 --no-pager
```

- 返回 400：检查文件是否为 WAV、是否超过 10 MB 或 30 秒、方法 ID 与参数是否正确。
- 返回 413：文件超过 10 MB，或 Nginx 请求体限制过小。
- 返回 429：已有请求在处理中，服务为单实例推理，请稍后重试。
- 返回 502：检查 `systemctl status a006` 与 `curl http://127.0.0.1:8000/health`。

## 7. 运行限制与清理

- 结果目录由 `OUTPUT_DIR` 指定，默认 `./results`；文件保留 1 小时，并在下一次请求时清理过期目录。
- 服务一次只处理一个请求，单请求约 2 秒；取消前端请求不会强制停止已开始的计算。
- 未配置鉴权与限流，仅适用于受控课程演示。公网长期开放前应增加鉴权、限流、持久化与定时清理。
- 本部署未复现论文全部攻击实验与差分隐私训练，签名评分不能解释为克隆概率。

## 8. 可选：Docker 与 Caddy

源码包中另附 `Dockerfile`、`compose.yaml` 与 `Caddyfile` 的容器化方案（未用于当前 systemd 部署）：Docker 构建时会自动安装 CPU 版 PyTorch 与依赖，Caddy 负责 HTTPS 和前端静态文件。若使用容器方案，需要提供域名并把 `DOMAIN` 环境变量设为该域名；未配置域名时容器不会启动 Web 服务。当前演示服务没有使用这套方案。
