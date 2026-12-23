# A045 五方法推理服务接口契约

- 日期：2026-11-27
- 对象：`algorithms/a045/backend/`（FastAPI，服务版本 `0.4.0-stage4`）
- 前端：`<本仓库根目录>`（课程平台页面，五方法 JSON 配置）
- 边界：仅回环监听、无鉴权、无 TLS、未公网部署；验收走 SSH 端口转发。接口契约以代码为准，本文件与 `backend/app.py`、`backend/settings.py` 同步维护。

---

## 1. 启动与地址

```bash
cd algorithms/a045
# 真实模型服务；默认只允许 127.0.0.1/localhost
.venv/bin/python -m backend --host 127.0.0.1 --port 8100 --log-level warning

# 前端预览（另一个仓库）
cd <本仓库根目录>
npm run build
npm run preview -- --host 127.0.0.1 --port 4173
```

- 服务默认地址：`http://127.0.0.1:8100`
- 前端预览：`http://127.0.0.1:4173`
- 非回环绑定会被启动器拒绝（除非显式设置 `A045_ALLOW_PUBLIC=1` 并自行补齐反代/TLS/访问控制）；本项目从未公网部署。
- 健康检查：`curl -s http://127.0.0.1:8100/healthz`

---

## 2. 端点总览

| 方法 | 路径 | 作用 |
|---|---|---|
| `GET` | `/healthz` | 健康、方法列表、运行限制、忙碌状态 |
| `POST` | `/process` | 上传音频并同步执行一个方法，返回产物 URL |
| `GET` | `/files/{task_id}/{filename}` | 下载结果 WAV 或报告 JSON |

没有任务轮询端点：`/process` 是同步请求，前端需把超时设置在服务端 `job_timeout_s` 之上（前端当前为 200 s）。

---

## 3. `GET /healthz`

响应示例（字段以实际运行值为准）：

```json
{
  "status": "ok",
  "service_version": "0.4.0-stage4",
  "pipeline_mode": "real",
  "uptime_s": 12.3,
  "jobs_completed": 0,
  "errors": 0,
  "busy": false,
  "methods": ["audio_seal", "perth", "parallel_ap", "masknet_at_p", "patfm"],
  "caliber": "raw-scores-only",
  "limits": {
    "max_upload_mb": 25.0,
    "max_seconds": 20.0,
    "min_seconds": 0.5,
    "job_timeout_s": 180.0,
    "queue_wait_s": 10.0,
    "artefact_ttl_s": 3600.0,
    "artefact_max_tasks": 200,
    "concurrent_jobs": 1,
    "torch_threads": 2,
    "accepted": "WAV / PCM, 8-48 kHz, 1-8 channels (downmixed to mono at 16 kHz)"
  }
}
```

`pipeline_mode=stub` 表示占位数据，不是推理结果；正式验收必须为 `real`。

---

## 4. `POST /process`

### 4.1 请求格式

`multipart/form-data`，字段如下：

| 字段 | 必填 | 类型 | 说明 |
|---|---|---|---|
| `method_id` | 是 | string | 五选一，见 4.2 |
| `audio` | 是 | file | WAV 容器；8–48 kHz；1–8 声道；服务端统一转 16 kHz 单声道 |
| `parameters` | 否 | string（JSON） | 缺省为 `{}`；必须是 JSON 对象；不同方法接受的键不同 |

音频校验顺序：文件非空 → 不超过 25 MB → 可被 libsndfile 读取 → `format == WAV` → 1–8 声道 → 无 NaN/Inf → 采样率 8–48 kHz → 转 16 kHz 后时长 0.5–20 s。上传文件名只用于报告，不参与路径。

### 4.2 方法 ID

| `method_id` | 页面标题 | 选中列 | 可接受参数 |
|---|---|---|---|
| `audio_seal` | AudioSeal 单路水印 | `A_only` | `message_bits` |
| `perth` | PerTh 单路水印 | `P_only` | `message_bits` |
| `parallel_ap` | Parallel A+P 直接叠加（论文 Eq. 1） | `Parallel` | `message_bits` |
| `masknet_at_p` | 历史 MaskNet 自适应路由（历史权重） | `MaskNet_AT_P` | `message_bits` |
| `patfm` | PA-TFM 时频复用（本项目实现，自设常数） | `PA-TFM` | `message_bits`、`rho`、`tonal_offset`、`smooth_kernel`、`power_match_to_parallel` |

参数规则：

- `message_bits`：16 位 `0/1` 字符串；默认 `1010000001000101`。发布版检测器固定 16 bit。
- `rho`：数值，`[0, 1]`，默认 `0.5`。
- `tonal_offset`：数值，`[0, 2]`，默认 `0.5`。
- `smooth_kernel`：`1–9` 的奇数整数，默认 `3`。
- `power_match_to_parallel`：布尔，默认 `false`。
- 未知键会被拒绝（400），不会静默忽略。

### 4.3 成功响应

HTTP 200，`application/json`：

```json
{
  "message": "AudioSeal 单路水印 处理完成：SNR 29.16 dB、A=0.9637、P=0.1234（原始分数，判读须配同请求的 clean/A_only/P_only 对照列，不使用阈值），耗时 2.8092 s。",
  "artifacts": [
    {
      "kind": "audio",
      "label": "水印后音频：AudioSeal 单路水印",
      "filename": "audio_seal_1a2b3c4d.wav",
      "url": "http://127.0.0.1:8100/files/<task_id>/audio_seal_1a2b3c4d.wav"
    },
    {
      "kind": "json",
      "label": "检测结果与运行记录（原始分数 + 对照列 + 溯源）",
      "filename": "report_1a2b3c4d.json",
      "url": "http://127.0.0.1:8100/files/<task_id>/report_1a2b3c4d.json"
    }
  ]
}
```

响应头：

- `X-Pipeline: real | stub`
- `X-Task-Id: <32 位十六进制>`

`message` 只是摘要；判读必须看报告 JSON，分数是原始分数、未应用阈值。

### 4.4 错误响应

统一为 `{"error": "<中文说明>"}`，并带对应 HTTP 状态码：

| 状态 | 场景 |
|---|---|
| `400` | 缺少 `method_id` / 未知方法 / 缺少 `audio` / `parameters` 非 JSON 或非对象 / 未知参数 / `message_bits` 非法 / 文件为空 / 非 WAV / 声道或采样率越界 / 时长越界 |
| `413` | 上传超过 25 MB |
| `500` | 模型内部错误（不泄露 traceback） |
| `503` | 单任务槽位被占用超过 `queue_wait_s`（默认 10 s） |
| `504` | 超过 `job_timeout_s`（默认 180 s），错误信息带停在的阶段 |

---

## 5. `GET /files/{task_id}/{filename}`

- `task_id` 必须是 32 位小写十六进制；`filename` 只允许 `A-Za-z0-9._-`，最长 96，禁止 `..`。
- 只允许访问该任务目录内的文件；路径穿越、任务不存在、文件被清理均返回 404。
- WAV 返回 `audio/wav`，报告返回 `application/json`，采用 `inline`。
- 产物默认保留 3600 s；后台每 300 s 清理一次，任务目录数量上限 200，超出按最旧删除。

---

## 6. 报告 JSON 结构（关键字段）

完整 schema 以实际文件为准，核心字段：

```json
{
  "method": {"id": "audio_seal", "title": "AudioSeal 单路水印", "selected_column": "A_only"},
  "parameters_used": {"message_bits": "1010000001000101"},
  "scores": {
    "selected": {"A": 0.9637, "A_window_count": 8, "A_windows": [], "A_original": 0.98, "P": 0.12, "P_rounded": 0.1, "P_min": 0.0, "P_max": 0.5},
    "controls": {"clean": {}, "A_only": {}, "P_only": {}, "Parallel": {}}
  },
  "deltas_vs_clean": {"A_minus_clean": 0.0, "P_minus_clean": 0.0, "A_minus_parallel": 0.0, "P_minus_parallel": 0.0},
  "objective": {"snr_db": 29.16, "residual_power": 0.0, "residual_rms": 0.0, "max_abs_residual": 0.0,
                "output_peak_abs": 0.0, "clip_fraction": 0.0, "n_samples_clamped": 0,
                "band_residual_energy": {}, "residual_power_A": 0.0, "residual_power_P": 0.0},
  "masks": null,
  "timings_seconds": {"residuals": 0.0, "mix": 0.0, "total": 2.8092},
  "memory_mb": {"rss_before_job": 0.0, "rss_after_job": 0.0, "process_peak_since_start": 0.0},
  "task_id": "<32 hex>",
  "created_utc_iso": "2026-11-27T00:00:00+00:00",
  "service_version": "0.4.0-stage4",
  "pipeline_mode": "real",
  "input": {"sha256": "...", "bytes": 0, "upload_name": "demo.wav", "container": "WAV",
            "subtype": "PCM_16", "sample_rate_in": 16000, "channels_in": 1,
            "seconds": 6.0, "samples_16k": 96000, "peak_abs_in": 0.0},
  "limits": {},
  "caliber": {},
  "provenance": {},
  "artefacts_retention": "..."
}
```

`masknet_at_p` 的 `masks` 含历史路由的 A/P 掩码分位数；`patfm` 的 `masks` 含实现说明、STFT/门控参数、两通道掩码分位数与诊断量。`provenance` 记录权重 SHA-256、上游 commit、线程数与模型加载耗时；不得把 `stub` 报告当推理结果。

---

## 7. 运行限制与安全姿态

| 项 | 默认值 |
|---|---|
| 最大上传 | 25 MB |
| 音频时长 | 0.5–20 s |
| 采样率 | 8–48 kHz（转 16 kHz） |
| 声道 | 1–8（转单声道） |
| 并发任务 | 1（单槽位） |
| 排队等待 | 10 s，超时 503 |
| 任务超时 | 180 s（阶段边界协作式检查） |
| 产物保留 | 3600 s / 200 个任务目录 |
| CORS 白名单 | `http://127.0.0.1:5173`、`http://localhost:5173`、`http://127.0.0.1:4173`、`http://localhost:4173` |
| 鉴权 | 无 |
| TLS | 无 |

环境变量：`A045_MAX_UPLOAD_MB`、`A045_MAX_SECONDS`、`A045_MIN_SECONDS`、`A045_QUEUE_WAIT_S`、`A045_JOB_TIMEOUT_S`、`A045_ARTEFACT_DIR`、`A045_ARTEFACT_TTL_S`、`A045_ARTEFACT_MAX_TASKS`、`A045_TORCH_THREADS`、`A045_CORS_ORIGINS`、`A045_PUBLIC_BASE_URL`、`A045_PIPELINE=real|stub`、`A045_ALLOW_PUBLIC=1`。

安全边界：服务只监听回环、无鉴权；任何公网暴露必须先补反向代理、TLS 与访问控制。完整部署方案见 `DEPLOYMENT.md`。

---

## 8. 前端配置对应关系

- 五方法 JSON：`<本仓库根目录>/public/methods/{audio_seal,perth,parallel_ap,masknet_at_p,patfm}.json`；
- `adapter.endpoint` 当前指向 `http://127.0.0.1:8100/process`；
- 前端请求使用 `credentials: 'omit'`，因此 CORS 不需要凭据；
- 前端请求超时 200 s，高于服务端 180 s；
- 方法身份与页面文案审计见 `docs/METHOD_DISPLAY_AUDIT.md`。

---

## 9. curl 示例（本机回环）

```bash
# 健康检查
curl -s http://127.0.0.1:8100/healthz | python3 -m json.tool

# AudioSeal 单路
curl -s -X POST http://127.0.0.1:8100/process \
  -F method_id=audio_seal \
  -F parameters='{"message_bits":"1010000001000101"}' \
  -F audio=@public/samples/audio_seal/input.wav \
  -H 'Expect:'

# PA-TFM 自定义参数
curl -s -X POST http://127.0.0.1:8100/process \
  -F method_id=patfm \
  -F parameters='{"message_bits":"1010000001000101","rho":0.5,"tonal_offset":0.5,"smooth_kernel":3,"power_match_to_parallel":false}' \
  -F audio=@public/samples/audio_seal/input.wav
```

上例音频路径以实际样例为准；演示样例为项目合成信号，报告中必须注明。

---

## 10. 不可声称

- 不把 `stub` 模式的占位数据当作推理结果；
- 不把原始分数当作已校准 TPR/FPR；
- 不把历史 `masknet_at_p` 当作论文 `MaskNet(A,P)`；
- 不把 `patfm` 当作论文 PA-TFM 数值；
- 不在无鉴权、无 TLS 的情况下把服务绑到可路由地址。