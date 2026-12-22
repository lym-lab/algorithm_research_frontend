# A100：NouveauVoice 语音匿名化

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | A100（课程选题编号） |
| 选题名称 | NouveauVoice：生成伪说话人的语音匿名化复现 |
| 成员 | 范星源（学号 1120241920，GitHub：`shuoye7`） |
| 分工 | 论文调研、NVAE 实现与训练、数据与验证、系统集成、华为云部署、文档与可视化 |
| 方法 ID | `nouveauvoice` |
| 本组仓库与提交分支 | https://github.com/shuoye7/algorithm_research_frontend/tree/nouveauvoice_submission |

本项目复现 NouveauVoice 的核心音频链路：输入一段 WAV 语音，先用 CAM++ 提取 192 维说话人 embedding，再由 8 组层级 NVAE 生成伪说话人 embedding，最后交给 CosyVoice2 语音转换模型，在尽量保留原语音内容的同时替换说话人音色，输出匿名语音和本次运行指标。项目已接入平台统一 HTTP 接口，并部署在华为云 ECS 上提供现场演示。

## 2. 论文与代码来源

- 论文：Meiying Melissa Chen, Anastasia Kuznetsova, Zhenyu Wang, Zhiyao Duan. **NouveauVoice: Generating Novel Pseudo Speakers for Voice Anonymization**. arXiv:2607.03985, 2026. https://arxiv.org/abs/2607.03985
- 使用的开源项目：CosyVoice2（ModelScope 模型 `iic/CosyVoice2-0.5B`），本项目仅使用其语音转换所需的 Flow、HiFT、tokenizer、CAM++ 等部件，跳过自回归 LLM。
- CosyVoice 源码版本：`06becc8476ae40d1cb9afe8143e7311e650a301c`（Apache-2.0，许可证保留在原始第三方项目中）。
- 本组算法代码位置：[algorithms/nouveauvoice](algorithms/nouveauvoice)
- 本组算法说明：[algorithms/nouveauvoice/README.md](algorithms/nouveauvoice/README.md)

本组在论文核心思路基础上完成了课程级实现、Gradio 页面、平台 HTTP 接口和小规模验证。NVAE checkpoint、CosyVoice2 权重和 LibriSpeech 原始数据因体积、许可证与提交规范不直接放入仓库；训练与获取方式见第 5、6 节。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 8 组层级 NVAE | 已完成 | [nvae/model.py](algorithms/nouveauvoice/nvae/model.py)、[scripts/train_nvae.py](algorithms/nouveauvoice/scripts/train_nvae.py)；训练 80 epoch，验证集重构余弦 `0.7446` |
| 数据与说话人 embedding | 已完成 | [scripts/extract_embeddings.py](algorithms/nouveauvoice/scripts/extract_embeddings.py)；40 位 LibriSpeech 说话人、1000 条语音，CAM++ 192 维 embedding，900 条训练 / 100 条验证 |
| 匿名强度曲线与基础分布指标 | 已完成 | [scripts/evaluate_nvae.py](algorithms/nouveauvoice/scripts/evaluate_nvae.py)；N=0 到 8，余弦 `0.7646 → 0.4619`，同时输出 Top-5 相似度、MMD 与 GMM 基线，见 [results/nvae_metrics.json](algorithms/nouveauvoice/results/nvae_metrics.json) |
| CosyVoice2-NV 端到端集成 | 已完成 | [pipeline/cosyvoice_backend.py](algorithms/nouveauvoice/pipeline/cosyvoice_backend.py)；只加载约 1.06GB 运行权重，CPU 可推理 |
| Gradio 演示前端 | 已完成 | [app.py](algorithms/nouveauvoice/app.py)；上传语音、设置强度和随机种子、试听结果、查看曲线与验证表 |
| 平台 HTTP 适配接口 | 已完成 | [api_server.py](algorithms/nouveauvoice/api_server.py)；同一端口保留 Gradio 页面，新增 `/process`、`/health`、`/files`，支持 CORS |
| 小规模端到端验证 | 已完成 | [scripts/run_validation.py](algorithms/nouveauvoice/scripts/run_validation.py)；3 个案例 × N=0/4/8 共 9 次推理，结果为 [results/validation_results.md](algorithms/nouveauvoice/results/validation_results.md) |
| 华为云部署 | 已完成 | Ubuntu 22.04 ARM64、2 vCPU / 16GB，systemd 服务 `nouveauvoice.service`，公网地址 `http://1.94.209.3:7862` |
| TFG 实验、完整 1000 条 EER/WER/UAR 协议、FACodec 后端 | 未纳入本次课程范围 | 当前是 CosyVoice2 单后端、课程级小规模复现 |

## 4. 输入、输出与参数

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 音频，支持 `audio/wav`、`audio/x-wav`、`audio/wave`、`audio/vnd.wave`（实际只接收 `.wav` 文件） | 是 | 最大 20 MB；推荐 3 至 8 秒清晰语音，单声道/双声道均可，过长的音频会增加 CPU 处理时间 |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `strength` | `integer` | 默认 `6`，范围 `1–8` | 替换前 N 组 NVAE 潜变量。N 越大，伪说话人通常离原说话人越远 |
| `seed` | `integer` | 默认 `42`，范围 `0–2147483647` | 控制先验采样随机性，相同输入与参数下便于复现实验设置 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 匿名输出语音 | WAV，24kHz | CosyVoice2 使用伪说话人 embedding 转换得到的匿名语音 |
| 本次运行指标 | JSON | `cosine_source_vs_pseudo_embedding`、`cosine_source_vs_anonymized_output`、`cosine_pseudo_vs_anonymized_output`、`privacy_gap`、时长、转换耗时、运行设备等 |

说明：网页实时结果与 HTTP 返回中的 `privacy_gap` 为 `1 - 源语音与匿名输出的 CAM++ 余弦`；验证表中的隐私间隔为 `1 - ECAPA 余弦`，两者使用不同模型，不能直接混用。

## 5. 环境与安装

- 已验证环境：Windows 本地开发机；华为云 Ubuntu 22.04 ARM64、2 vCPU / 16 GiB 内存；CPU 推理，无需 GPU/CUDA。
- Python：3.10；核心依赖：PyTorch 2.3.1 CPU、Gradio 5.4.0、FastAPI 0.115.6、Uvicorn 0.30.0、NumPy 1.26.4、soundfile 0.12.1、onnxruntime 1.18.0 等。
- 依赖文件：[algorithms/nouveauvoice/requirements.txt](algorithms/nouveauvoice/requirements.txt)

安装算法环境：

```bash
cd algorithms/nouveauvoice
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

模型与权重：

- CosyVoice2 运行文件从 ModelScope `iic/CosyVoice2-0.5B` 获取，放置到目录 `COSYVOICE_MODEL_DIR`，需要 `flow.pt`、`hift.pt`、`campplus.onnx`、`speech_tokenizer_v2.onnx`、`cosyvoice2.yaml`；不下载 2GB 的 `llm.pt`。
- NVAE checkpoint 由 `python scripts/train_nvae.py --epochs 80` 训练生成并保存到 `checkpoints/nvae_small.pt`（约 3.5MB）。该权重不随 PR 提交，本组云端服务已部署该文件。
- 训练数据来自 LibriSpeech `test_clean` 的 40 位说话人、1000 条语音；原始数据不随 PR 提交，可用 `scripts/extract_embeddings.py` 重新生成 `data/campplus_embeddings.npz`。

## 6. 启动与运行

### 6.1 启动算法服务

华为云当前通过 systemd 启动：

```bash
systemctl status nouveauvoice.service
```

服务实际执行：

```bash
cd /opt/nouveauvoice/app
COSYVOICE_MODEL_DIR=/opt/nouveauvoice/models/cosyvoice2 \
APP_HOST=0.0.0.0 APP_PORT=7862 \
PUBLIC_BASE_URL=http://1.94.209.3:7862 \
/opt/nouveauvoice/venv/bin/python /opt/nouveauvoice/app/api_server.py
```

本地或其他服务器启动：

```bash
cd algorithms/nouveauvoice
export COSYVOICE_MODEL_DIR=/path/to/cosyvoice2
python api_server.py
```

启动后：

- Gradio 演示页：`http://SERVER:7862/`
- 健康检查：`GET http://SERVER:7862/health`
- 算法接口：`POST http://SERVER:7862/process`（`multipart/form-data`）
- 结果文件：`GET http://SERVER:7862/files/<filename>`

接口示例：

```bash
curl -X POST http://1.94.209.3:7862/process \
  -F audio=@public/samples/nouveauvoice/input_case02.wav \
  -F method_id=nouveauvoice \
  -F 'parameters={"strength":6,"seed":42}'
```

成功时返回匿名 WAV 和指标 JSON 的 HTTP 地址；错误时返回非 200 状态码和 `{"error": "易读的错误说明"}`。

### 6.2 启动前端

```bash
npm install
npm run dev
```

在终端显示的地址（默认 `http://127.0.0.1:5173`）打开平台。在“方法集合”中搜索 **NouveauVoice 语音匿名化**，或直接访问 `#/methods/nouveauvoice`。

### 6.3 第一次运行

1. 打开方法详情页，点击“用样例试一试”载入 `samples/nouveauvoice/input_case02.wav`。
2. 确认参数为 `strength=6`、`seed=42`，点击“开始处理”。
3. 等待约 20 至 30 秒（CPU 单次推理），页面显示匿名输出语音和本次指标 JSON。
4. 点击播放或下载匿名 WAV，也可以下载 JSON 指标记录。

算法配置文件：[public/methods/nouveauvoice.json](public/methods/nouveauvoice.json)

### 6.4 运行文件与清理

服务返回的音频和指标报告保存在云端 `/opt/nouveauvoice/app/outputs/api/`，文件名前缀为 `nouveauvoice_`，当前为课程演示保留，不自动过期。需要清理时执行：

```bash
rm -f /opt/nouveauvoice/app/outputs/api/nouveauvoice_*.wav
rm -f /opt/nouveauvoice/app/outputs/api/nouveauvoice_*.json
```

浏览器取消等待只会中止前端请求，不会强制终止服务端已经开始的 CPU 推理。

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| LibriSpeech `case_02`（4.4 秒） | [input_case02.wav](public/samples/nouveauvoice/input_case02.wav) | [output_case02_N6_seed42.wav](public/samples/nouveauvoice/output_case02_N6_seed42.wav) | `strength=6`, `seed=42` | 音色发生变化但内容基本保留；本次源-伪说话人余弦约 `0.4541`，源-匿名输出约 `0.5044`，伪说话人-匿名输出约 `0.8190`，隐私间隔 `0.4956`，转换约 `21.8` 秒 |

样例指标文件：[metrics_case02_N6_seed42.json](public/samples/nouveauvoice/metrics_case02_N6_seed42.json)

小规模验证摘要（3 个案例 × N=0/4/8 的均值）：

| 强度 N | CAM++ 余弦↓ | ECAPA 余弦↓ | 隐私间隔（1-ECAPA）↑ | Whisper tiny WER↓ |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.5097 | 0.1251 | 0.8749 | 2.08% |
| 4 | 0.4689 | 0.1097 | 0.8903 | 0.00% |
| 8 | 0.4382 | 0.1289 | 0.8711 | 0.00% |

完整逐案例结果见 [results/validation_results.md](algorithms/nouveauvoice/results/validation_results.md) 与 [results/validation_results.json](algorithms/nouveauvoice/results/validation_results.json)。

## 8. 验证与已知限制

- `npm test`：通过（平台原有契约与处理测试）。
- `npm run build`：通过（Vite 生产构建）。
- HTTP 接口实际验证：`GET /health` 返回 200；`POST /process` 使用 `case_02.wav`、`N=6`、`seed=42` 返回 200，WAV 与 JSON 结果地址均可访问；错误 `method_id` 返回 400，越界 `strength` 返回 422；CORS 允许 `*` 来源。
- 当前公网接口：`http://1.94.209.3:7862/process`，仅提供 HTTP；平台本地 `npm run dev` 使用 HTTP 页面可正常调用，如果前端部署在 HTTPS 页面下，浏览器可能因混合内容策略阻止 HTTP 接口调用。
- 仅支持 WAV，推荐 3 至 8 秒语音；CPU 单条约 18 至 30 秒，长音频会更慢；服务端用串行锁避免并发推理争抢内存，高并发场景未做压力测试。
- 项目是课程级复现：CosyVoice2 单后端、40 位说话人 / 1000 条 embedding、3 案例 × 3 强度验证；TFG 实验、论文完整 1000 条 EER/WER/UAR 协议和 FACodec 后端未纳入。
- 云端没有登录鉴权与限流，公网接口仅用于课程演示，请只上传有授权的语音素材。

## 9. 附加文档

- [算法实现与部署说明](algorithms/nouveauvoice/README.md)
- [NVAE 强度曲线与基础分布指标](algorithms/nouveauvoice/results/nvae_metrics.json)
- [3 案例 × 3 强度验证报告](algorithms/nouveauvoice/results/validation_results.md)
- [平台接口实现 api_server.py](algorithms/nouveauvoice/api_server.py)
- [平台方法配置 public/methods/nouveauvoice.json](public/methods/nouveauvoice.json)
- [样例运行指标 JSON](public/samples/nouveauvoice/metrics_case02_N6_seed42.json)

第三方项目来源与许可证：CosyVoice（https://github.com/FunAudioLLM/CosyVoice ，本组使用的源码提交 `06becc8476ae40d1cb9afe8143e7311e650a301c`，Apache License 2.0）；NouveauVoice 论文版权归原作者所有。
