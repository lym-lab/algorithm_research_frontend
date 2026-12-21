# A046 Linux 与华为云部署

> **历史记录（第三阶段部署）**：下文数据、环境和未完成事项均对应当时的实验版本。最终状态、正式权重和现行运行方式见 [根 README](../../README.md)、[最终复现指南](../FINAL_REPRODUCTION.md) 和[最终评估](../research/stage7/STAGE7_FORMAL_EVALUATION_REPORT.md)。历史 A/B 标识分别指唐丹霖、吴涵语。

在 `algorithms/group_a046_discretewm` 下执行。经实测使用 Python 3.12。MP3 失真需要含 libmp3lame 的 FFmpeg。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r deploy/requirements-cpu.txt
A046_PYTHON="$PWD/.venv/bin/python" sh deploy/start.sh
curl -f http://127.0.0.1:8000/healthz
```

`deploy/start.sh` 默认在回环地址启动 Waitress。可用 `A046_PORT`、`A046_HOST` 和 `A046_NUM_THREADS` 调整。唐丹霖 模型交付后，用同一解释器安装其依赖，在服务端设置 `A046_CHECKPOINT_PATH`。健康检查会把已配路径、尚未验证推理的模型标为 `configured_unverified`。模型缺失返回 503。

```sh
docker build -f deploy/Dockerfile -t a046-discretewm:stage3 .
docker run --rm -p 127.0.0.1:8000:8000 a046-discretewm:stage3
```

本阶段实测 CPU 依赖锁、独立虚拟环境、Linux 启动、健康检查、真实两客户端并发及浏览器上传下载。Dockerfile 包含非 root 用户与健康检查。执行环境无 Docker 或 Podman，容器构建和华为云运行待上机。详见 部署测试日志（历史归档路径 `logs/deployment.log`，未随Git分发；按对应阶段原始归档或复现指南恢复）。

- 用真实域名和证书替换 `deploy/nginx.example.conf` 的演示值。代理转发 `/healthz`、`/api/process` 和 `/api/results/`。
- 课程方法配置使用真实 API 的 HTTPS 地址。结果 URL 为相对 API 地址。跨域前端地址填入 `A046_ALLOWED_ORIGINS`，多项以逗号分隔。
- 云安全组按实际所需开放 443，管理连接限制到授权来源，8000 留在内部回环或容器网络。DNS、TLS、外网联调及课程正式提交需在已授权实例上验证。
- Flask 保留 5 MiB 上传限制、90 秒 PCM16 上限、两个并行处理槽、任务独立临时目录和限时结果缓存。若有多个进程或副本，需让结果请求回到创建结果的实例，或使用经过组内选择的外部存储方案。
