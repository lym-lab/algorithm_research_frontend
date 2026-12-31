# 算法服务接口说明（`algorithms/server/`）

一个进程同时提供两个方法的 HTTP 接口，默认 `127.0.0.1:8765`：

| 路径 | 方法 | 作用 |
| --- | --- | --- |
| `/process` | POST | F0 合成说话人匿名化（方法 ID `group_lcxzhy_f0_anonymization`） |
| `/process_t8` | POST | T8 语音匿名化（方法 ID `t8_speaker_anonymization`） |
| `/files/<文件名>` | GET | 取回 `server_outputs/` 下的结果 wav / 报告 json |
| `/health` | GET | 健康检查，返回两个方法 ID 与模型标签 |
| `/methods/<方法ID>.json` | GET | 返回方法配置，并把 `adapter.endpoint` 动态改写成当前请求的 Host 与端口 |

## 请求

`POST multipart/form-data`，字段与算法接入规范一致：

| 字段 | 类型 | 内容 |
| --- | --- | --- |
| `audio` | 文件 | WAV / FLAC，服务端自动转单声道 16 kHz；时长 0.5–180 秒，配置里的 `max_mb` 是 25 MB |
| `parameters` | JSON 字符串 | F0：`{"seed": 42, "pitch_strength": 1.0}`；T8：`{"system": "admix", "seed": 42}` |

参数说明：

- `seed`：决定匿名目标说话人（或 T8 的音色 / Admixture 分支），整数，范围 0–2147483647；同一输入同一 seed 结果可复现。
- `pitch_strength`（仅 F0）：0.5–1.0，1.0 为完全使用回归器预测的 F0，小于 1.0 时与源语音原始 F0 在对数域混合；服务端会截断到 0.05–1.0。
- `system`（仅 T8）：`admix`（默认）、`knn`、`tts`、`conv_base`、`conv_adv`、`conv_adv_disc` 六选一，其他值返回 400。

## 响应

成功返回 200 和 `{"message": "...", "artifacts": [...]}`，每次两个产物：匿名化语音 wav 与 JSON 报告，`url` 指向 `/files/<文件名>`。失败返回 400 或 500 与 `{"error": "..."}`。所有响应都带 `Access-Control-Allow-Origin: *`。

处理过程：上传字节先写到 `server_outputs/` 下的临时文件，读入后跑对应链路，产物写成 `anonymized_<8位id>.wav` / `report_<id>.json`（T8 为 `t8_anonymized_` / `t8_report_` 前缀）。临时文件用完即删，结果文件一直保留在 `server_outputs/`，需要时手工清理。

## 目录定位

`server_app.py` 按相对位置找模型，不写死绝对路径：

```text
algorithms/server/            HERE，服务本身与 server_outputs/
algorithms/group_lcxzhy_f0_anonymization/   F0 推理包（f0anon/、models/、SA-toolkit/）
algorithms/t8_speaker_anonymization/    T8 引擎（engine.py、models/、third_party/）
```

前端静态文件从仓库根目录的 `public/` 提供（`/methods/*.json`、`/samples/*`），页面本身由根目录的 `npm run dev` 或 `npm run build` 提供，服务不再自带构建产物。
