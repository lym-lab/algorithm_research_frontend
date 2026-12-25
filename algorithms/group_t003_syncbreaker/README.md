# SyncBreaker 平台 HTTP 适配服务（第 T003 组）

本目录提供对接统一前端（`algorithm_research_frontend`）的同步 HTTP 适配服务 `adapter_server.py`，调用本组独立源码仓库 [panzhixin0650-droid/SyncBreaker](https://github.com/panzhixin0650-droid/SyncBreaker)（commit `3387dc5`）完成实际保护与评测。

## 依赖与权重准备

1. 克隆并初始化 SyncBreaker 主仓库（已内置华为云 ModelArts V100 / AutoDL 一键环境与权重脚本）：

```bash
git clone https://github.com/panzhixin0650-droid/SyncBreaker.git
cd SyncBreaker
git checkout 3387dc5

# 方式 A：在线自动拉取公开权重（国内默认走 hf-mirror.com）
bash scripts/setup_cloud.sh

# 方式 B：使用百度网盘离线权重包（链接见根目录 README，提取码 mw4f）
# (cd /path/to/SyncBreaker_Weights && sha256sum -c SHA256SUMS.txt) && \
#   WEIGHTS_ARCHIVE=/path/to/SyncBreaker_Weights/syncbreaker_weights.tar bash scripts/setup_cloud.sh
```

## 启动适配接口

```bash
SYNCBREAKER_ROOT=/path/to/SyncBreaker \
python3 algorithms/group_t003_syncbreaker/adapter_server.py --host 127.0.0.1 --port 8025
```

- 健康检查：`GET http://127.0.0.1:8025/health`
- 处理接口：`POST http://127.0.0.1:8025/process`（`multipart/form-data`，含 `portrait`、`audio`、`method_id`、`parameters`）
- 结果文件：`GET http://127.0.0.1:8025/files/<job_id>/<filename>`（已配置 CORS 响应头）
- 任务缓存：默认写入系统临时目录或 `--jobs-dir` 指定目录，服务启动及每次校验通过的 `POST /process` 请求都会自动清理超过 `--ttl-hours`（默认 24 小时）的旧任务；也可直接删除任务目录手动清理。
- 取消与日志行为：前端点击取消会立即中止浏览器等待并关闭连接，由于后端通过阻塞子进程串行执行任务，已进入执行队列的请求会运行至当前任务结束或报错后释放锁，失败时会把子进程日志写入 `<job_dir>/error.log` 以便排查。
