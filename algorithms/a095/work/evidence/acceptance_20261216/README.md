# A095 演示验收原始产物（2026-12-16）

本目录保存 2026-12-16 在华为云 CPU 服务器（仅回环 `127.0.0.1`）上对 A095 服务与课程平台前端接入做演示验收得到的原始产物。**自动化验收不替代浏览器人工点击/试听**（人工项见仓库根 `BROWSER_ACCEPTANCE.md` §3–§7）。

- 服务：`http://127.0.0.1:8000`（FastAPI，CPU 单 worker，pid 9106）
- 预览：`http://127.0.0.1:4174`（`vite preview`，pid 9108）
- 输入素材：`work/inputs/source_male_4s.wav`（16 kHz 单声道 4.0 s；rms −22.54 dBFS、peak −7.49 dBFS）
- 参数：`projection_preset=smooth21`、`diffusion_steps=30`（官方默认预设）

## 文件清单

| 文件 | 内容 |
| --- | --- |
| `frontend-verification/anonymized.wav` | 真实推理 A 输出，22050 Hz 单声道，4.574 s，201,772 B |
| `frontend-verification/metrics.json` | 推理 A 指标：job `67935338a474`；CAM++ **0.242729**；输出 rms −7.08 dBFS、peak 0.0、clipped_ratio 0.074586；队列 0 s、推理 94.54 s、指标 3.22 s、总 97.76 s |
| `e2e-smooth21/anonymized.wav` | 真实推理 B 输出，4.493 s，198,188 B |
| `e2e-smooth21/metrics.json` | 推理 B 指标：job `0d50cd3bcd8a`；CAM++ **0.342597**；输出 rms −6.88 dBFS、peak 0.0、clipped_ratio 0.070262；队列 0 s、推理 79.26 s、指标 3.28 s、总 82.54 s |
| `e2e-smooth21/verification.json` | 真实 HTTP `/process` 响应记录：HTTP 200、请求墙钟 84.47 s、消息文本、2 个产物 URL（`files/0d50cd3bcd8a/anonymized.wav` 198,188 B、`files/0d50cd3bcd8a/metrics.json` 1,866 B）与指标副本 |
| `api_error_paths_and_assets.json` | 7 条错误路径（400/413/415/422）的原始响应，以及 `/healthz`、`/api/jobs` 与预览 6 个资源的 HTTP 状态和字节数 |
| `checksums.sha256` | 本目录文件的 SHA-256 清单（`sha256sum -c checksums.sha256`） |

## 两次真实推理的差异（已知行为，不是回归）

AR 与扩散采样未固定随机种子，同输入重复推理的时长与 CAM++ 会不同：A 为 4.574 s / CAM++ 0.242729，B 为 4.493 s / CAM++ 0.342597；页面样例（离线输出 6.56 s、CAM++ 约 0.276；服务任务 `f998d8bf7543` 为 5.07 s / CAM++ 0.324）同样受随机性影响。所有输出均由官方 `inference_v2.convert_voice_v2` 代码路径真实推理产生，未做任何逐字节重放声明。

## 错误路径（全部可读中文、无 traceback）

| 场景 | HTTP | 提示 |
| --- | ---: | --- |
| 未知 `method_id=a095_ghost` | 400 | `method_id 不受支持，应为 a095_voice_anonymization。` |
| `projection_preset=smooth99` | 400 | `projection_preset 必须是 smooth21, smooth, global, token 之一。` |
| `diffusion_steps=99` | 400 | `diffusion_steps 范围是 10–50。` |
| 6.0 秒 WAV | 422 | `CPU 单任务最多处理 5.0 秒音频（当前约 6.0 秒），请先截取片段。` |
| 0.20 秒 WAV | 422 | `音频太短（0.20 秒），请上传至少 0.8 秒的语音。` |
| 11 MB 文件 | 413 | `音频文件不能超过 10 MB。` |
| `.txt` 文本 | 415 | `请上传常见音频文件（WAV / MP3 / FLAC / OGG / M4A）。` |

## 健康检查与预览资源

| URL | HTTP | 字节 |
| --- | ---: | ---: |
| `http://127.0.0.1:8000/healthz` | 200 | — |
| `http://127.0.0.1:8000/api/jobs` | 200 | — |
| `http://127.0.0.1:4174/` | 200 | 704 |
| `http://127.0.0.1:4174/methods/index.json` | 200 | 87 |
| `http://127.0.0.1:4174/methods/a095_voice_anonymization.json` | 200 | 4,018 |
| `http://127.0.0.1:4174/samples/a095_voice_anonymization/input.wav` | 200 | 128,044 |
| `http://127.0.0.1:4174/samples/a095_voice_anonymization/output.wav` | 200 | 289,324 |
| `http://127.0.0.1:4174/samples/a095_voice_anonymization/metrics_smooth21_4s.json` | 200 | 1,457 |

## 复现命令（在 `/root/research/A095-reproduction` 执行）

```bash
# 真实推理 A：走平台自己的 contract.js + runAlgorithm()（Node 22，约 1.5–2 分钟）
node platform/scripts/verify_frontend.mjs \
  --audio work/inputs/source_male_4s.wav --preset smooth21 --steps 30 \
  --out work/evidence/acceptance_20261216/frontend-verification

# 真实推理 B：直接按平台协议发 /process（约 1.5 分钟）
.venv/bin/python platform/scripts/verify_e2e.py \
  --audio work/inputs/source_male_4s.wav --preset smooth21 --steps 30 \
  --out work/evidence/acceptance_20261216/e2e-smooth21

# 校验本目录
sha256sum -c checksums.sha256
```

健康/错误路径检查不触发推理（仅参数与文件校验），结果见 `api_error_paths_and_assets.json`。

## 仍未覆盖

- 浏览器页面渲染、按钮点击、音频试听与下载交互、前端错误提示展示（服务器无浏览器）；
- HTTPS / 公网访问（当前仅回环 + SSH 隧道）。
