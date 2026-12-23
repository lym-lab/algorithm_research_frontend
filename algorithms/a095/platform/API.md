# A095 算法服务接口

- 服务：`platform/service`（FastAPI，CPU 单 worker）
- 默认地址：`http://127.0.0.1:8000`
- 平台方法 ID：`a095_voice_anonymization`
- 协议：HTTP 同步 multipart；平台不轮询任务 ID，`POST /process` 返回即结果

接口实现：`platform/service/app/main.py`；任务与推理：`app/jobs.py`、`app/inference.py`；
上传与解码：`app/media.py`；CAM++ 指标：`app/metrics.py`。

## 1. 端点总览

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `POST` | `/process` | 上传音频并同步执行匿名化，返回 artifacts |
| `GET` | `/` | 服务名、方法 ID、端点与限值 |
| `GET` | `/healthz` | 依赖检查与队列状态；依赖缺失返回 503 |
| `GET` | `/api/jobs/{job_id}` | 单个任务状态、阶段、耗时、日志尾部 |
| `GET` | `/api/jobs` | 最近 20 个任务 |
| `GET` | `/files/...` | 结果静态文件（音频、JSON） |

平台只使用 `/process`；其余端点用于运维与问题定位，任务状态仅保存在内存中。

## 2. `POST /process`

### 2.1 请求字段（`multipart/form-data`）

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `method_id` | string | 是 | 必须为 `a095_voice_anonymization` |
| `parameters` | string（JSON） | 否 | 默认 `{}`；字段见 2.2 |
| `audio` | file | 是 | WAV / MP3 / FLAC / OGG / M4A；服务端用 ffmpeg 解码为 16 kHz 单声道 |

上传限制：最大 10 MB（`A095_MAX_UPLOAD_MB`）；解码后时长 0.8–5 秒
（`A095_MIN_INPUT_SEC` / `A095_MAX_INPUT_SEC`）。视频与未知类型返回 415。

### 2.2 `parameters`

| 字段 | 类型 | 默认 | 允许值 |
| --- | --- | --- | --- |
| `projection_preset` | string | `smooth21` | `smooth21`、`smooth`、`global`、`token` |
| `diffusion_steps` | integer | 30 | 10–50 |
| `intelligibility_cfg_rate` | number | 按预设 | 0–5；留空使用预设值 |
| `similarity_cfg_rate` | number | 按预设 | 0–5；留空使用预设值 |

- `smooth21`：projection=smooth、kernel=21、scale1=1.1、scale2=2.8（论文推荐）；
- `smooth` 与本服务的 `smooth21` 使用同一官方预设；
- 未知字段、非整数步数、越界系数返回 400。

示例：

```json
{"projection_preset": "smooth21", "diffusion_steps": 30}
```

### 2.3 成功响应（200）

```json
{
  "message": "A095 Smooth-21 Projected CFG 真实 CPU 推理完成。CAM++ 源-输出说话人相似度 0.3242（同一说话人自比为 1.0）。输出时长 5.07 秒。推理 332.4 秒，总耗时 337.6 秒。",
  "artifacts": [
    {
      "kind": "audio",
      "label": "匿名化音频",
      "filename": "anonymized.wav",
      "url": "files/<job_id>/anonymized.wav"
    },
    {
      "kind": "json",
      "label": "本次实验指标（CAM++、音频统计、参数与耗时）",
      "filename": "metrics.json",
      "url": "files/<job_id>/metrics.json"
    }
  ]
}
```

- `message` 中的预设名跟随实际 `projection_preset`（2026-11-27 起；此前固定显示
  Smooth-21）。Smooth-21 请求的文案与历史 E2E 记录一致；
- `url` 为相对路径（默认）。平台按接口 URL 解析为 `http://127.0.0.1:8000/files/...`；
  部署在 `/a095/` 前缀下时为 `https://域名/a095/files/...`；
- 若设置 `A095_PUBLIC_BASE_URL`，则返回该绝对前缀下的 URL；
- `metrics.json` 包含：参数与有效配置、CAM++ 相似度、输入/输出音频统计
  （采样率、时长、LUFS、峰值、削波比例）、排队/推理/指标耗时。

### 2.4 错误响应

业务错误体为 `{"error": "可读说明"}`；缺少 `audio` 字段时由 FastAPI 返回
`{"detail": [...]}`（前端显示为 HTTP 422）。

| 状态码 | 场景 |
| --- | --- |
| 400 | `method_id` 不支持、`parameters` 非法 JSON/未知字段/越界 |
| 409 | 任务被取消（客户端断开或服务取消） |
| 413 | 文件超过 10 MB、空文件 |
| 415 | 非音频类型、视频、扩展名不支持 |
| 422 | 解码失败、时长 <0.8 秒或 >5 秒、推理失败、输出异常 |
| 429 | 排队已满（1 个运行 + 1 个等待；再多立即拒绝） |
| 500 | 上传/解码内部错误 |
| 504 | 请求等待超时（`A095_REQUEST_TIMEOUT_SEC`，默认 1500 秒）或推理超时（1200 秒） |

取消行为：客户端断开连接后服务在 2 秒内检测并终止推理进程组
（`SIGTERM`，10 秒后 `SIGKILL`）。

## 3. 状态与运维端点

### `GET /`

返回服务名、`method_id`、`process_endpoint`、`health`、`jobs` 与限值。

### `GET /healthz`

```json
{
  "ok": true,
  "problems": [],
  "queue": {"waiting": 0, "running": 0}
}
```

检查项：官方 `run.sh`、模型配置、AR 参考、venv Python、CAM++ 脚本。
**不检查** Hugging Face 缓存与 `pretrained/` 权重；这两类缺失时 `/healthz`
仍可能为 200，但推理会失败。依赖缺失返回 503。

### `GET /api/jobs/{job_id}`

返回 `job_id`、`status`（queued/running/succeeded/failed/cancelled/timed_out）、
`phase`、`parameters`、`queue_seconds`、`inference_seconds`、`metrics_seconds`、
`elapsed_seconds`、`effective_config`、`speaker_similarity`、`audio`、`timing`、
`log_tail` 等。不存在或已清理返回 404。

### `GET /api/jobs`

最近 20 个任务与队列状态。

### `GET /files/<job_id>/<filename>`

静态结果目录（`work/.../platform/data/results`）。允许跨域（CORS 默认 `*`），
支持音频与 JSON 下载。

## 4. 并发、超时与清理

| 配置 | 默认 | 说明 |
| --- | --- | --- |
| `A095_MAX_INPUT_SEC` | 5 | CPU 安全上限；4 秒实测峰值 2448 MB |
| `A095_MAX_QUEUE` | 1 | 1 个运行 + 1 个等待；再多返回 429 |
| `A095_WORKERS` | 1 | 不要增加：每进程独立加载模型 |
| `A095_JOB_TIMEOUT_SEC` | 1200 | 推理超时杀进程组 |
| `A095_REQUEST_TIMEOUT_SEC` | 1500 | 同步 HTTP 等待上限（含排队） |
| `A095_METRICS_TIMEOUT_SEC` | 180 | CAM++ 指标超时 |
| `A095_RETAIN_HOURS` | 24 | 上传与结果清理周期 |
| `A095_CORS_ORIGINS` | `*` | 生产应设为前端精确 origin |

## 5. 调用示例

```bash
# 健康检查
curl -s http://127.0.0.1:8000/healthz | python3 -m json.tool

# 真实推理（同步等待，4 秒音频在当前 8 vCPU 实例约 85–115 秒）
curl -s -X POST http://127.0.0.1:8000/process \
  -F method_id=a095_voice_anonymization \
  -F 'parameters={"projection_preset":"smooth21","diffusion_steps":30}' \
  -F audio=@public/samples/a095_voice_anonymization/input.wav | python3 -m json.tool

# 下载 artifact（job_id 来自上一步）
curl -O http://127.0.0.1:8000/files/<job_id>/anonymized.wav
curl -O http://127.0.0.1:8000/files/<job_id>/metrics.json

# 任务状态
curl -s http://127.0.0.1:8000/api/jobs/<job_id> | python3 -m json.tool
```

## 6. 部署要点

- uvicorn 只开 1 个 worker；并发由内部队列控制；
- Nginx 需 `client_max_body_size 12m`、`proxy_read_timeout 1800s`，并把 `/a095/`
  前缀剥掉后转发到 8000；
- 服务无内置鉴权；公网长期开放需网关限流/WAF，或仅演示时段开放；
- 服务重启后内存中的任务查询丢失，结果文件仍保留至清理时间；
- 完整部署步骤见 `platform/README.md` §6 与 `platform/deploy/`。