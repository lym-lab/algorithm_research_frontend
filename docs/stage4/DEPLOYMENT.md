# A046 第四阶段生产部署方案

> **历史记录（第四阶段部署）**：下文数据、环境和未完成事项均对应当时的实验版本。最终状态、正式权重和现行运行方式见 [根 README](../../README.md)、[最终复现指南](../FINAL_REPRODUCTION.md) 和[最终评估](../research/stage7/STAGE7_FORMAL_EVALUATION_REPORT.md)。历史 A/B 标识分别指唐丹霖、吴涵语。

Linux x86-64 上已用新 Python 3.12 环境安装 CPU 依赖，并实际运行课程静态构建、Waitress、Nginx 1.26.3、本地 TLS、自签名测试证书、Chrome、并发上传和失真报告。对真实 ECS、ARM、系统级 systemd 和公网证书的实测留待授权机器。

| 方案 | 前端与接口 | 可用条件 |
| --- | --- | --- |
| 同一台 ECS | Nginx 静态站与 `/api/process`、`/api/results/` 使用同一 HTTPS origin。前端配置写实际站点的完整 API URL | 可控制静态站与后端部署，防火墙对受众开放 443。使用同一地址时不需要跨域名单 |
| 老师统一 HTTPS 前端 | 本组只对外提供 HTTPS 后端。老师的方法 JSON 写本组真实 HTTPS API URL，服务端 `A046_ALLOWED_ORIGINS` 写老师页面的完整 origin | 需要老师确认 origin、可从外网访问的 API、证书和 DNS。返回的相对结果地址由平台按 API endpoint 解析 |

课程合同的 `adapter.endpoint` 校验要求完整 HTTP(S) URL，无用户名密码；输出相对地址用 endpoint 作为 base。HTTPS 页面不应调用公网 HTTP。课程上游已按固定提交 `bc0f3995608f42b1b225e087f8062287e32376b7` 的 `src/lib/contract.js` 与 `src/services/algorithms.js` 核对。正式仓库仍由组内管理。[课程 Fork](https://github.com/Wuhanyu405/algorithm_research_frontend)

## CPU 依赖与静态产物

在 `algorithms/group_a046_discretewm` 下运行。Linux 使用 `.venv/bin/python`，Windows 使用 `.\.venv\Scripts\python.exe`。当前 Windows 命令给出对应路径，实际部署测试为 Linux。

```sh
python -m venv .venv
python -m pip install -r deploy/requirements-cpu.txt
python -m deploy.stage4.serve --host 127.0.0.1 --port 8000
python -m deploy.stage4.verify_http --base http://127.0.0.1:8000 --wav ../../public/samples/group_a046_discretewm/input.wav
```

创建虚拟环境后，先激活它，或把后三条中的 `python` 替换成明确的虚拟环境解释器。24 kHz WAV 路径只依赖 CPU 环境。MP3 失真需系统 FFmpeg 有 libmp3lame。可选唐丹霖 模型在同一解释器中另装其独立依赖，并设置 `A046_CHECKPOINT_PATH`。CPU 环境可以不安装 PyTorch、PESQ 或 Matplotlib。实验依赖另见 `deploy/stage4/requirements-research-cpu.txt` 与正式模型交接。跨架构先检查锁定依赖的目标 wheel 和 FFmpeg 编码器。aarch64 若需替换无 wheel 版本或源码构建，应重新跑测试与资源基准。

在同一目录生成静态文件。实际已构建的本地例子在 `artifacts/A046_frontend_local_tls.zip`，其中方法地址为 `https://localhost:8443/api/process`，只用于复现本地 TLS 演示。生产构建用实际可访问地址重新生成。`--stage` 是新建构建目录，原课程源码不会被覆盖。

```sh
python -m deploy.stage4.build_frontend --upstream PATH_TO_COURSE_CHECKOUT --stage PATH_TO_NEW_BUILD --endpoint REAL_API_URL
python -m deploy.stage4.serve --frontend PATH_TO_NEW_BUILD/dist --host 127.0.0.1 --port 8000
```

`serve --frontend` 可做本地静态交付检查。部署 Nginx 时更建议让 Nginx 直接服务 `dist/`，Waitress 处理 API。`deploy/stage4/nginx.conf.example` 示范 HTTPS、请求体、速率及代理。提交到系统配置前填入真实域名、证书和 `dist` 路径，用 `nginx -t` 验证。非容器路径是已在此环境验证的主路径。旧 Dockerfile 仍保留，当前环境缺容器引擎。

## 限流、健康与隐私

- Waitress 绑定回环或受控内部接口，两个并发处理槽，繁忙返回 503。代理对处理入口限速，超限 429。音频上限 5 MiB，反向代理为 multipart 留 64 KiB。代理区段超时及客户端体积以实际场景校验。示例 `nginx.conf` 的 4 req/s 是本地演示设置，不是容量承诺。
- `/healthz` 检查服务响应，`/readyz` 给 CPU、静态站和 Lite 配置状态。Lite `configured_unverified` 仅表示查到包和权重文件。先用 `probe_model` 对真实权重执行嵌入、读盘及提取；缺权重实际返回 `unavailable`。
- 上传使用每请求独立临时目录，处理退出后删除。结果使用高熵令牌及单进程有界内存缓存，默认 48 MiB 和 20 分钟，返回 `private, no-store`。Nginx 示例关闭结果路由的访问日志，仍应限制代理错误日志和令牌传播；服务不需要保留用户音频。
- `a046.service.example` 使用非特权用户、故障重启、私有临时目录和只读程序目录。复制后核对 `User`、工作目录、解释器、权重可读性和 `EnvironmentFile`。缓存与进程绑定，实际重启试验中旧令牌为 404。多实例需要会话粘滞或外部短时结果存储设计。
- 本地 TLS 以测试证书和 `localhost` 完成，测试过同源、许可跨源、拒绝多余来源、Range、413、429 与 503。两客户端 12 次正常请求全 200。测得客户端中位 81.4 ms、最大 246.1 ms，服务峰值 RSS 约 133.3 MiB。24 个瞬时请求返回 2 个 200、19 个 429、3 个 503。数值仅代表所测 x86-64 CPU 与样例音频。
- 对课程演示可从 2 vCPU/1 Gi吴涵语的 CPU 预算开始评估；实际最小规格、长录音吞吐、动态限流和神经模型内存由目标机压测决定。公网提供 HTTPS 时只开放所需 443，8000 保持内部。真实域名、TLS 证书、安全组、公网可达性及真实模型容量均待上机验收。

测试证据 本地反代和浏览器（历史归档路径 `logs/proxy.log`，未随Git分发；按对应阶段原始归档或复现指南恢复） · 独立 CPU 环境和重启（历史归档路径 `logs/cpu_restart.log`，未随Git分发；按对应阶段原始归档或复现指南恢复） · 模型探针（历史归档路径 `logs/model_probe.json`，未随Git分发；按对应阶段原始归档或复现指南恢复） · [Nginx 官方限流说明](https://docs.nginx.com/nginx/admin-guide/security-controls/controlling-access-proxied-http/)

## 本地工程补充

课程 checkout 使用 pnpm-lock.yaml 时，构建工具选择 Corepack pnpm 10.12.4 和 `--frozen-lockfile`；`--reuse-local-node-modules` 使用离线缓存重建链接，不复制 node_modules。复制范围限前端源、静态资源、测试和锁文件。Windows 直接用根目录 start_backend.bat 启动 Stage 4 服务；公开 HTTPS 前先用 verify_http.py 和 `/readyz` 检查。

目标机先运行 `python -m deploy.stage4.preflight --frontend PATH_TO_DIST --base http://127.0.0.1:8000`，检查真实依赖、FFmpeg 编码器、静态文件和健康接口。唐丹霖 的探针需先审查源码并提供独立 SHA256，示例增加 `--sha256 EXPECTED_SHA256 --reviewed-source --width 8 --position-mode fixed`，32 位及 localized 同理，模型缺失仍明确返回 unavailable。
