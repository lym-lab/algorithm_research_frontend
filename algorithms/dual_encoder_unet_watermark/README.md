# 双编码器 U-Net 音频水印 · 算法服务与复现说明

> 方法 ID：`dual_encoder_unet_watermark`
> 论文：Wen, Tan, Li, Hu. *A robust audio watermarking method based on dual-encoder U-Net and short-time Fourier transform.* Cyber Security and Applications 4 (2026) 100129.
> 对应平台方法配置：`public/methods/dual_encoder_unet_watermark.json`

本目录是提供给“算法研究平台”使用的算法服务代码（`webapp/server.py` + `src/`）与运行说明。服务实现平台的 HTTP 接入协议（`POST /platform/process`，multipart/form-data，返回 `{message, artifacts}`），并保留原演示页接口（`/`, `/api/embed`）。

## 1. 环境与依赖

- Python：3.10.12（线上 ECS 实测）/ 3.11（本地实测）均可
- 依赖：`torch>=2.4`、`numpy>=1.26`、`soundfile>=0.12`、`lameenc>=1.6`（见 `requirements.txt`）
- 硬件：CPU 可跑（单次 10 s 约数秒）；有 CUDA GPU 自动可用；权重加载内存约 1 GB
- 不需要原始数据集；目录内不含模型权重，需按第 3 步下载到 `checkpoints/`

```bash
python -m pip install -r requirements.txt
```

## 2. 启动算法服务

```bash
# 在 algorithms/dual_encoder_unet_watermark/ 目录下
python webapp/server.py --host 127.0.0.1 --port 8000
# 默认加载：20bit=checkpoints/curric20_long.pt
#          100bit=checkpoints/fma_ilv2_snr10.pt+checkpoints/fma_ilv2_norm.pt（双解码器集成）
```

- 平台协议接口：`POST http://127.0.0.1:8000/platform/process`
- 健康检查：`GET http://127.0.0.1:8000/platform/health`
- 当前公共仓库里的方法配置指向的线上服务为 `http://124.70.99.251:8000/platform/process`；如本地启动服务，把 `public/methods/dual_encoder_unet_watermark.json` 的 `adapter.endpoint` 改成本地地址即可（或启动时把 `--port 8000` 保持默认，直接改 endpoint 即可）。

## 3. 权重下载与放置

权重不纳入 Git（课程规范禁止提交模型权重）。三份权重均从本项目线上服务下载：

```bash
mkdir -p checkpoints
curl -L -o checkpoints/fma_ilv2_snr10.pt  http://124.70.99.251:8000/platform/weights/fma_ilv2_snr10.pt
curl -L -o checkpoints/fma_ilv2_norm.pt   http://124.70.99.251:8000/platform/weights/fma_ilv2_norm.pt
curl -L -o checkpoints/curric20_long.pt   http://124.70.99.251:8000/platform/weights/curric20_long.pt
```

| 文件 | 大小 | SHA-256 |
|---|---|---|
| `fma_ilv2_snr10.pt`（100 bit 主力 / 嵌入用） | 8,704,921 B | `7870a72beba67585dfba252b4238c1bc9b2011683541dd32b140d8d1ae29cc5c` |
| `fma_ilv2_norm.pt`（100 bit 集成解码成员） | 8,704,611 B | `e53b6cb3d2a5db02fc9772a3120d0da37412eef5d5358f7dcc44d87a75e46ef3` |
| `curric20_long.pt`（20 bit / 2 s 演示） | 8,704,355 B | `c0dffcbe222407d82f6ef367bda00a2b8c616b155f58da98e4d23acb04d5331e` |

> 线上服务持续可用时可不本地起服务；方法配置默认直接指向线上 ECS。若 ECS 不可用，本地起服务后改用 `http://127.0.0.1:8000/platform/process`。

## 4. 平台协议接口

前端按平台契约（`docs/算法接入规范.md`）发送：

```bash
curl -X POST http://127.0.0.1:8000/platform/process \
  -F "input_file=@../../public/samples/dual_encoder_unet_watermark/input.wav;type=audio/wav" \
  -F "method_id=dual_encoder_unet_watermark" \
  -F 'parameters={"watermark_mode":"100bit"}'
```

返回示例：

```json
{
  "message": "已嵌入 100 bit 水印（100bit）：嵌入 SNR 32.65 dB，读回准确率 100.00%。",
  "artifacts": [
    {"kind": "audio", "label": "含水印音频（100 bit）", "filename": "input_watermarked.wav", "url": "http://127.0.0.1:8000/platform/files/xxxxxxxxxxxx_wm.wav"},
    {"kind": "json", "label": "嵌入验证报告", "filename": "input_report.json", "url": "http://127.0.0.1:8000/platform/files/xxxxxxxxxxxx_report.json"}
  ]
}
```

- 请求字段：`input_file`（WAV 文件）；`parameters`（JSON 字符串，含 `watermark_mode`: `100bit` / `20bit`，缺省 `100bit`）；`method_id` 可带可不带（仅计入报告）
- 只接受 **16-bit PCM WAV**（单声道/双声道自动混成单声道）并重采样 48 kHz；其它编码（MP3/FLAC/24-bit）请先转 16-bit PCM WAV
- 输入长度：`100bit` 取 10 s、`20bit` 取 2 s；过长截断，不足循环补齐
- 结果文件保存在 `outputs/platform/`，以 12 位 hex ID 命名；服务不做自动清理，可手动删除旧文件
- 请求同步处理（10 s 音频约 2–5 秒）；前端取消等待会中断 HTTP 请求，但服务端可能仍在完成当前计算；无任务队列、无鉴权

## 5. 方法说明（模型在做什么）

- **嵌入**：48 kHz 单声道 → STFT（960/480/960 Hann，1001 帧）→ 取 0–8 kHz 的 160 个频点作为 `M_l` → 编码器输出相对扰动并加到幅度谱（`M' = M + p·(M + ε)`，`ε` 为全局相对地板）→ 与高频原样合回、保留原相位 iSTFT 还原 48 kHz WAV。
- **读回**：对含水印 WAV 的幅度谱，解码器按频率可靠度加权聚合 + 逐比特池化 → 100（或 20）个 logit → 与写入比特比较得 ACC；同时计算嵌入 SNR。
- **100-bit 线上模式**：嵌入用 `fma_ilv2_snr10.pt`；解码对 `snr10` 与 `norm` 两个解码器的 logits 取平均（`fma_ilv2_norm.pt` 补音量 0.1 鲁棒性）。
- **20-bit 模式**：`curric20_long.pt`，2 s / 20 bit 演示槽位。

## 6. 已验证结果（与项目报告一致）

- 平台内样例（原创合成音乐，10 s）：**嵌入 SNR 32.65 dB，比特准确率 100.00%**（100 bit 全部读回）
- 25 项攻击 × 3 数据集（n=200，单模型 `snr10`）：FMA **99.80%** / GTZAN **99.92%** / LibriSpeech **99.58%**（论文 99.76 / 99.77 / 99.91）；FMA 嵌入 SNR **32.50 dB**（论文 32.41）
- 逐项：75 项仅 2 项落后超过 1 点（Libri 雨声 −6.66、Libri 音量 0.1 −2.63）；其余 30 项在 0–1 点、43 项反超或持平
- 长度 100→800 bit 攻击均值：99.96 / 99.29 / 98.28 / 97.35 / 96.15
- 注意：LibriSpeech 以上的 99.58% 来自 60/40 混合域改进版（Libri 训练集参与训练、测试说话人不重叠），**不是严格零样本**；严格纯 FMA 零样本版 `rev` 为 99.67 / 99.86 / 98.87。

## 7. 已知限制

- 仅支持 16-bit PCM WAV（≤20 MB）；不是通用音频解码器（平台侧 accept 也限制 WAV）
- 网页/接口只演示**干净信道**嵌入与读回；25 项攻击（AWGN、ESC-50 环境噪声、回声、低通、重采样、音量、重量化、中值滤波、MP3、淡入淡出及组合）的鲁棒性为离线评测，不在该 HTTP 接口中暴露攻击参数
- 无鉴权、无 HTTPS（端口 8000）；若平台前端页以 HTTPS 提供会出现混合内容，请使用本地 HTTP 前端或在前方加 HTTPS 反向代理
- 无并发控制与磁盘清理；线上为 `systemd` 常驻单服务
- 固定演示载荷（seed 0 的 100/20 bit 向量），不是可配置文本载荷；真实部署可改为接收外部 bit/ID 参数
- 论文复现的已知剩余差距：LibriSpeech 雨声 93.19% vs 论文 99.85%（−6.66）；归因与 5 条负结果见项目报告与 [复现验证摘要](../../docs/复现验证摘要.md)
