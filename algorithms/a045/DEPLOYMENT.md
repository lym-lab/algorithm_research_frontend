# A045 · 阶段 4 部署与安全方案（T504）

**一句话结论**：本轮所有对外访问都走 SSH 端口转发，模型服务只监听回环地址；正式验收前需要补的是"TLS + 同源反向代理 + 访问控制 + 资源限制"四件事，其中域名与备案流程的费用/时长我**没有查询报价，全部标注为待核**，不做推算。

---

## 1. 当前实测网络姿态

| 项 | 实测值 | 证据来源 |
|---|---|---|
| 模型服务监听 | `127.0.0.1:8100`（仅回环） | `ss -ltnp` |
| 前端静态服务 | `127.0.0.1:4173`（仅回环，`vite preview --host 127.0.0.1`） | `ss -ltnp` |
| 实例地址 | 内网 `192.168.0.167`（华为云 VPC），**未向公网开放任何新端口** | `hostname -I`；安全组未改动 |
| TLS | 无 | 本轮不购置证书 |
| 鉴权 | **无**（接口本身没有账号/令牌机制） | `backend/app.py` 路由 |
| 结果文件 | 服务端 `outputs/web/<task_id>/`，TTL 3600 s、上限 200 个任务目录，超出按最旧清理 | `backend/settings.py` + `tests/test_web_service.py` |

无鉴权 + 可路由地址 = 启动器直接拒绝，本轮实测过两条拒绝路径：

```text
$ A045_PIPELINE=real .venv/bin/python -m backend --host 0.0.0.0 --port 8123
拒绝启动：0.0.0.0 是可路由地址，而接口无鉴权。
本轮只做 SSH 端口转发验证；确认已完成反代/TLS/访问控制后，再设 A045_ALLOW_PUBLIC=1 显式放行。
exit=2

$ A045_PIPELINE=stub .venv/bin/python -m backend --host 0.0.0.0 --port 8124
拒绝启动：stub 管线不得绑定到非回环地址。
exit=2
```

即：**在反代与访问控制真正生效之前，这台机器不存在"把无认证模型服务暴露到 VPC/公网"的路径**；`A045_ALLOW_PUBLIC=1` 是我方自己给自己设的关卡，不是开关便利。

## 2. 本轮验收通道：SSH 端口转发（学生机 → ECS）

在你的 Windows（或任意有 OpenSSH 客户端的机器）上执行，保持会话不关闭：

```powershell
ssh -N -L 4173:127.0.0.1:4173 -L 8100:127.0.0.1:8100 root@<ECS 公网地址>
```

然后本地浏览器打开 `http://127.0.0.1:4173/`，方法页点"开始处理"即会打到 `http://127.0.0.1:8100/process`。

**诚实说明这一项做到什么程度**：服务端前置条件已实测（仅回环监听、越界绑定被拒、`credentials:'omit'` 的 CORS 默认白名单为 5173/4173 的 `127.0.0.1` 与 `localhost` 四种拼写——阶段 5 T513 补入预览端口 4173 并实测预检 200 + ACAO）；但**隧道本身没有从学生机端到端跑过一次**，因为我在这个 SSH 会话里没有客户端私钥（`ssh -o BatchMode=yes root@127.0.0.1` → `Permission denied (publickey,password)`）。因此"隧道可用"目前的依据是端口姿态与配置正确性，不是学生机的实测记录。第一次从你机器上连时，如果 4173 打不开，先看 ECS 上 `vite preview` 是否还在跑（本轮验证用的临时进程，重启后不会自启）。

同一台机上做闭环程序化验证（不依赖浏览器）的命令，记录见 `evidence/stage4/frontend_closed_loop.json`：

```bash
cd <本仓库根目录>
npm run build
(npm run preview -- --port 4173 --strictPort &)
A045_APP_URL=http://127.0.0.1:4173 \
A045_SERVICE_URL=http://127.0.0.1:8100/process \
node scripts/verify_closed_loop.mjs
```

## 3. 正式部署方案（验收前需要补齐的四件事）

### 3.1 TLS + 同源反向代理（推荐先做，其它三项挂在它下面）

结论：**前后端放在同一个 HTTPS 域名下，用路径区分**，这样同时解决三个问题——助教指令要求的"前端 HTTPS 则后端也必须 HTTPS"、混合内容（https 页面调 http 接口会被浏览器直接拦掉）、以及 CORS（同源后 `A045_CORS_ORIGINS` 甚至可以留空）。

```nginx
server {
    listen 443 ssl http2;
    server_name a045.<域名>;                      # 待核：域名与证书
    ssl_certificate     /etc/letsencrypt/live/a045.<域名>/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/a045.<域名>/privkey.pem;
    ssl_protocols TLSv1.2 TLSv1.3;

    client_max_body_size 26m;                     # 后端 25 MB 上限 + multipart 边界，二者必须同向对齐
    add_header X-Content-Type-Options nosniff always;
    add_header Strict-Transport-Security "max-age=31536000" always;

    location / {                                  # 助教前端静态产物
        proxy_pass http://127.0.0.1:4173;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-Proto https;
    }

    location /api/ {                              # 模型服务：只在这里放行长任务
        proxy_pass http://127.0.0.1:8100/;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-Proto https;
        proxy_read_timeout 200s;                  # > 后端 job_timeout_s = 180 s
        proxy_send_timeout 200s;
        proxy_request_buffering on;
    }
}
server { listen 80; server_name a045.<域名>; return 301 https://$host$request_uri; }
```

配套的后端启动参数（关键是让结果文件的下载 URL 也变成 HTTPS 同源地址，否则页面会把 `http://127.0.0.1:8100/files/...` 交给 `<audio src>` 而浏览器拒绝加载）：

```bash
A045_PUBLIC_BASE_URL=https://a045.<域名>/api/ \
A045_CORS_ORIGINS=https://a045.<域名> \
A045_ALLOW_PUBLIC=1 \
.venv/bin/python -m backend --host 127.0.0.1 --port 8100
```

`A045_ALLOW_PUBLIC` 在这套方案里其实**不需要**：服务仍绑 `127.0.0.1`，由 nginx 转发。保持回环绑定是刻意的——这样任何"忘记配反代/忘记开鉴权"的失误都会在 `ss -ltnp` 上立刻看得见，而不是先暴露再发现。

前端要改的两处（一行一处，属方法配置而非架构）：`public/methods/{audio_seal,perth,parallel_ap,masknet_at_p,patfm}.json` 里的 `adapter.endpoint` 由 `http://127.0.0.1:8100/process` 改为 `https://a045.<域名>/api/process`，并同步 `description` 中"当前接口仅通过 SSH 端口转发访问，未开放公网"那句限制说明。

### 3.2 访问控制（按省事程度排序，三选一）

| 方案 | 配置量 | 适合场景 | 缺点 |
|---|---|---|---|
| A. nginx Basic Auth（`auth_basic` + `htpasswd`，只挂在 `/api/`） | 最小 | 助教验收时给一个账号 | 凭据走 HTTP Basic，必须已有 TLS |
| B. 源 IP 白名单（`allow <助教/我方出口 IP>; deny all;`） | 小 | 验收期固定 IP | 对方 IP 变动即失效；共享出口 IP 无隔离 |
| C. 反向代理前置 OIDC/临时签名 URL | 大 | 长期公开演示 | 超出课程需要 |

**推荐 A**，并把口令与账号只经一次性通道下发、验收后即轮换。无论选哪种：**模型服务本身不做鉴权这件事必须由反代兜住**，这也是启动器拒绝 `0.0.0.0` 的理由。

### 3.3 资源限制（2 vCPU / 3.6 GiB / 无 swap，必须假设会被打满）

用 systemd 把两个进程纳入 cgroup 限额，避免"一次上传把整机拖死"：

```ini
# /etc/systemd/system/a045-model.service
[Unit]
Description=A045 audio watermark model service
After=network.target

[Service]
Type=simple
WorkingDirectory=algorithms/a045
ExecStart=algorithms/a045/.venv/bin/python -m backend --host 127.0.0.1 --port 8100
Environment=A045_TORCH_THREADS=2
Environment=A045_JOB_TIMEOUT_S=180
Environment=A045_MAX_UPLOAD_MB=25
Environment=A045_MAX_SECONDS=20
Environment=A045_ARTEFACT_TTL_S=3600
Restart=on-failure
RestartSec=5
MemoryMax=2.2G          # 实测单任务峰值 RSS 800.8 MB，留 2 倍以上余量且给系统留 1.4 G
MemoryHigh=1.8G
CPUQuota=180%           # 2 vCPU 整机留一点给 sshd 与 nginx
TasksMax=128
ProtectSystem=strict
ReadWritePaths=algorithms/a045/outputs
PrivateTmp=true
NoNewPrivileges=true
```

服务内已有的四道闸（都测过，不必在反代重做）：单任务串行锁（超出即 503，`/healthz` 的 `busy` 字段可观测）、上传字节上限、解码后时长与采样率校验、180 s 协作式超时。systemd 的 `MemoryMax` 是**兜底**，不是替代——它的行为是 OOM-kill 整个进程，届时所有在途请求一起失败，这正是要避免的层级。

### 3.4 结果文件与磁盘

- 产物目录固定在 `outputs/web/`（已在 `.gitignore` 内），TTL 与数量上限由服务自管；
- 磁盘实测：系统盘 42 GB，当前可用 32.9 GB；单任务约 200 KB（6 s 音频样例），`artefact_max_tasks=200` 的上界约 40 MB，可忽略；
- 需要在部署后加一条 `RuntimeDirectory` 或定时任务核对：`du -sh outputs/web`，若接近预期上界说明清理逻辑没跑（服务在每次 `/process` 入口顺带清扫，长时间空闲不触发）。

### 3.5 证书与域名（**成本与时长未查询，全部待核**）

- 华为云国内 region 的域名解析对外提供 Web 服务通常需要 **ICP 备案**，流程时长我未查询，不编造数字；
- 证书可选 Let's Encrypt（`certbot --nginx`，免费，需 80 端口可达）或华为云免费/付费证书（价格**未查询**）；
- 如果验收允许，**最省事的替代方案**是继续用 SSH 隧道 + 把 `127.0.0.1:4173/8100` 明确写进提交说明，完全不引入域名与证书；这与"必须 HTTPS"的条款是否冲突需要你先与助教确认（我的理解：条款针对的是"公网访问"场景，隧道内没有 TLS 但也不出公网）。

## 4. 上线前检查清单

```bash
# 1 姿态：只应有 127.0.0.1 的模型端口 + nginx 的 80/443
ss -ltnp | grep -E ':(80|443|4173|8100)'
# 2 拒绝越过关卡的绑定仍然生效
A045_PIPELINE=real .venv/bin/python -m backend --host 0.0.0.0 --port 8123   # 期望 exit=2
# 3 后端契约测试（32 项无权重 + 9 项真实模型，opt-in）
.venv/bin/python -m unittest discover -s tests -p 'test_web_service*.py'
A045_RUN_REAL_TESTS=1 .venv/bin/python -m unittest tests.test_web_service_real
# 4 前端目录与产物
cd <本仓库根目录> && npm test && npm run build
# 5 真实 HTTP 证据（分数必须与 T305 离线记录逐位相符）
.venv/bin/python scripts/t501_http_evidence.py
# 6 网页闭环（导入助教代码，非复制实现）
A045_APP_URL=https://<域名> A045_SERVICE_URL=https://<域名>/api/process node scripts/verify_closed_loop.mjs
# 7 从学生机验证 HTTPS 与降级：http://<域名> 必须 301，TLS 版本与 HSTS 头存在
curl -sI http://<域名> | head -3
# 8 鉴权确实生效（未登录访问 /api/healthz 必须 401）
curl -s -o /dev/null -w '%{http_code}\n' https://<域名>/api/healthz
```

判据：第 2 步非 0 退出、第 5 步 `machine_facts` 与分数一致、第 6 步 `problems: []`、第 8 步返回 401。

## 5. 本轮没做、也不该顺手做的事

- 未申请/购买域名与证书，未开安全组任何新端口，未 `apt install nginx/certbot`（属新增系统软件包，需你批准）；
- 未把服务写成可开机自启（第 3.3 的 unit 只是方案，未落盘、未 `systemctl enable`）；
- 未做压测/并发容量评估：单任务 3.0–3.5 s、串行锁意味着并发用户只会排队到 503，这是**设计选择**而非性能结论；
- 前端未做浏览器人工点击（无浏览器环境），React 渲染层的验收仍记为"未验证"，见 `frontend_closed_loop.json` 的 `not_covered`。
