# 第N053组：基于双编码器 U-Net 与 STFT 的鲁棒音频水印

> 本文件为本组提交分支的根目录说明，重写自平台[小组 README 模板](docs/小组README模板.md)。平台原始说明保留在 [docs/平台原始说明_algorithm_research_frontend.md](docs/平台原始说明_algorithm_research_frontend.md)。

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第N053组（单人组） |
| 选题名称 | 基于双编码器 U-Net 与 STFT 的鲁棒音频水印（闭源论文复现） |
| 成员 | 蒋宇宣（学号 1120241933，GitHub 用户名 `echoingbagpipeindistance`），独立完成复现、训练、评测、服务部署与平台接入全部工作 |
| 方法 ID | `dual_encoder_unet_watermark` |
| 本组仓库与提交分支 | https://github.com/echoingbagpipeindistance/algorithmresearchfrontend （分支 `submission_dual_encoder_watermark`） |

本方法面向 **48 kHz 音频（10 s，单声道）的内容水印**：在幅度谱的 0–8 kHz 频带内嵌入 100 bit 盲水印（或 20 bit 短音频槽位），水印听不可感知，且不依赖原始音频即可从带水印音频中读回。目标效果是把论文在 25 项攻击 × 3 个数据集上的比特准确率与嵌入音质对齐到论文水平。论文为闭源（无公开代码与权重），本组按论文公开描述从零重建网络、数据管线、训练与评测，并额外做了若干可复现的改进；本平台演示为干净信道下的嵌入与盲读，25 项攻击的鲁棒性为离线评测结果。

## 2. 论文与代码来源

- 论文：Shuangbing Wen, Hanzhong Tan, Jun Li, Tao Hu. *A robust audio watermarking method based on dual-encoder U-Net and short-time Fourier transform.* Cyber Security and Applications, Vol. 4 (2026), 100129. 链接：https://www.sciencedirect.com/science/article/pii/S2772918426000068
- 使用的 baseline / 开源项目：**无**。论文未公开代码与权重，本组实现全部为自行编写；仅用自实现的 STFT-QIM 作为音质/鲁棒性参照（不冒充论文口径，结果只出现在[验证摘要](docs/复现验证摘要.md)）。
- 本组算法代码：本仓库 [`algorithms/dual_encoder_unet_watermark/`](algorithms/dual_encoder_unet_watermark/README.md)（推理服务 `webapp/server.py` + 模型/前端/失真层 `src/`）。训练与评测脚本在作者项目目录中离线运行，未纳入本仓库。
- 第三方许可证与引用：算法代码为本人复现编写；运行依赖 `torch`（BSD-3-Clause）、`numpy`（BSD-3-Clause）、`soundfile`（BSD-3-Clause）、`lameenc`（LGPL-2.1）。平台原有代码与文档沿用本仓库原内容，来源为 lym-lab/algorithm_research_frontend（本组仅在提交分支上新增方法配置、样例、算法目录与文档，未改动平台原有组件）。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| STFT 前端（960 窗 / 480 步 / Hann，1001 帧，取 0–8 kHz 的 160 频点）与 iSTFT 还原 | 已完成 | `src/dsp.py`；样例输出与输入同长度 48 kHz 波形，SNR 可复算 |
| 双分支 U-Net + 多尺度融合（Mass）编码器，残差参数化 + 全局相对地板 | 已完成 | `src/models.py`（约 2.15 M 参数）；生成相对扰动 `p·(M+ε)` 写入幅度谱 |
| 15×15 卷积 + 逐比特池化解码器，频率维可靠度加权 | 已完成 | `src/models.py`（`freq_weight` 分支）；离线逐项评测验证 |
| 可学习失真层（ReDS）与自推实现 | 已完成 | `src/reds.py`、`src/reds_cond.py`；离线消融与鲁棒性评测验证 |
| 论文模型的同构重建与 100 bit / 20 bit 两套权重 | 已完成 | 权重不随仓库分发，见 §5 下载方式；两套权重均已在线上服务加载 |
| 本组改进：交错比特布局 + 延迟增广、mean 池化、全局相对地板、bin 能量可靠度加权、噪声难度下界（10 dB）、双解码器 log 集成 | 已完成 | 均为 `src/` 与训练脚本中的可配置项，影响与数据见[验证摘要](docs/复现验证摘要.md) §2–§3 |
| 平台 HTTP 接入（multipart、`parameters` JSON、CORS、结果文件下载、健康检查、权重下载） | 已完成 | [`webapp/server.py`](algorithms/dual_encoder_unet_watermark/webapp/server.py)；`POST /platform/process`、`GET /platform/health`、`GET /platform/files/*`、`GET /platform/weights/*` |
| 方法配置、索引与真实输入输出样例 | 已完成 | `public/methods/dual_encoder_unet_watermark.json`、`public/methods/index.json`、`public/samples/dual_encoder_unet_watermark/{input,output}.wav` |
| 25 项攻击 × 3 数据集离线评测、逐项对照、长度/消融/负结果 | 已完成 | 结果汇总见[验证摘要](docs/复现验证摘要.md) §3–§4；脚本在作者项目目录 |
| 公开文本载荷自定义 | 未完成（未验证） | 当前为固定演示载荷（seed 0 的 100/20 bit 向量），不是任意文本 |

## 4. 输入、输出与参数

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `input_file` | 音频，WAV（`audio/wav`、`audio/x-wav`、`audio/wave`） | 是 | ≤ 20 MB；仅 **16-bit PCM WAV**（单/双声道自动混为单声道）；自动重采样 48 kHz；`100bit` 取前 10 s（不足循环补齐），`20bit` 取 2 s |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `watermark_mode` | select（`100bit` / `20bit`） | 默认 `100bit`，选项 `100bit`、`20bit` | `100bit`：论文 10 s / 100 bit 协议（嵌入用 `fma_ilv2_snr10.pt`，解码用 `snr10+norm` 双解码器集成）；`20bit`：2 s / 20 bit 短音频演示（`curric20_long.pt`） |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| `input_watermarked.wav`（含水印音频） | WAV，48 kHz / 单声道 / 16-bit，10 s（`100bit`）或 2 s（`20bit`） | 嵌入水印后的音频；听感与输入接近 |
| `input_report.json`（嵌入验证报告） | JSON | `method_id`、`watermark_mode`、`payload_bits`、`embedding_snr_db`（嵌入 SNR，dB）、`bit_accuracy_percent`（盲读比特准确率）、`input_filename`、`input_duration_sec`、`processed_duration_sec`、`sample_rate_hz`、`model`、`checkpoint`、`elapsed_sec`、`note` |

## 5. 环境与安装

- 已验证环境：Windows 11 + Python 3.11（本地，torch 2.7.1+cu118、numpy 2.4.4、soundfile 0.14.0）；Ubuntu + Python 3.10.12（华为云 ECS，线上服务）。
- 硬件：CPU 可跑（单次 10 s 约 2–5 秒）；有 CUDA GPU 自动使用；权重加载内存约 1 GB，不要求显存（8 GB 显存可训练）。线上为 CPU 实例。
- 依赖文件：[`algorithms/dual_encoder_unet_watermark/requirements.txt`](algorithms/dual_encoder_unet_watermark/requirements.txt)（`torch>=2.4`、`numpy>=1.26`、`soundfile>=0.12`、`lameenc>=1.6`）。
- 权重：不纳入 Git（课程规范禁止提交权重），需下载到 `algorithms/dual_encoder_unet_watermark/checkpoints/`。当前从本组线上服务直接下载；网盘镜像：百度网盘 https://pan.baidu.com/s/1TZ4a0KVI_-xzdxnfHukmvg 提取码：med7（与线上 `/platform/weights/*` 同一文件，SHA-256 一致）。

```bash
# 1) 安装依赖（建议虚拟环境；在 algorithms/dual_encoder_unet_watermark/ 下执行）
python -m pip install -r requirements.txt

# 2) 下载权重到 checkpoints/（约 26 MB）
mkdir -p checkpoints
curl -L -o checkpoints/fma_ilv2_snr10.pt  http://124.70.99.251:8000/platform/weights/fma_ilv2_snr10.pt
curl -L -o checkpoints/fma_ilv2_norm.pt   http://124.70.99.251:8000/platform/weights/fma_ilv2_norm.pt
curl -L -o checkpoints/curric20_long.pt   http://124.70.99.251:8000/platform/weights/curric20_long.pt
```

| 权重 | 大小 | SHA-256 |
| --- | --- | --- |
| `fma_ilv2_snr10.pt`（100 bit 主力 / 嵌入） | 8,704,921 B | `7870a72beba67585dfba252b4238c1bc9b2011683541dd32b140d8d1ae29cc5c` |
| `fma_ilv2_norm.pt`（100 bit 集成解码成员） | 8,704,611 B | `e53b6cb3d2a5db02fc9772a3120d0da37412eef5d5358f7dcc44d87a75e46ef3` |
| `curric20_long.pt`（20 bit / 2 s） | 8,704,355 B | `c0dffcbe222407d82f6ef367bda00a2b8c616b155f58da98e4d23acb04d5331e` |

## 6. 启动与运行

算法配置文件：[public/methods/dual_encoder_unet_watermark.json](public/methods/dual_encoder_unet_watermark.json)，其中 `adapter.endpoint` 默认指向本组线上服务 `http://124.70.99.251:8000/platform/process`（HTTP，无鉴权，当前在线）。

**方式 A：直接使用线上服务（默认，推荐）**

1. 确认在线：`curl http://124.70.99.251:8000/platform/health` 返回服务状态 JSON。
2. 在仓库根目录安装并启动前端（Node.js 22+）：
   ```bash
   npm install
   npm run dev
   ```
   打开终端打印的本地地址（如 `http://localhost:5173`），在“方法集合”查找 **双编码器 U-Net 音频水印**（类别“内容水印”）。
3. 进入方法详情，使用自带样例“原创合成音乐嵌入 100 bit 水印”，或在“开始处理”上传自己的 16-bit PCM WAV，参数保持 `100bit`，点击“开始处理”。
4. 约 2–5 秒返回：`含水印音频（100 bit）` 可在线试听与下载（WAV），`嵌入验证报告` 可下载（JSON，含嵌入 SNR 与读回准确率）。服务端结果文件同时保存在服务目录的 `outputs/platform/`（12 位 hex 命名），不自动清理，可手动删除旧文件。

**方式 B：本地启动算法服务**（修改 `public/methods/dual_encoder_unet_watermark.json` 的 `adapter.endpoint` 为 `http://127.0.0.1:8000/platform/process`，或在“接入算法”页导入配置后改地址）

```bash
# 在 algorithms/dual_encoder_unet_watermark/ 下启动
python webapp/server.py --host 127.0.0.1 --port 8000
# 默认加载：20bit=checkpoints/curric20_long.pt
#          100bit=checkpoints/fma_ilv2_snr10.pt+checkpoints/fma_ilv2_norm.pt

# 直接验证平台协议（仓库根目录执行）
curl -X POST http://127.0.0.1:8000/platform/process \
  -F "input_file=@public/samples/dual_encoder_unet_watermark/input.wav;type=audio/wav" \
  -F "method_id=dual_encoder_unet_watermark" \
  -F 'parameters={"watermark_mode":"100bit"}'
```

预期返回 `{"message": "已嵌入 100 bit 水印（100bit）：嵌入 SNR 32.65 dB，读回准确率 100.00%。", "artifacts": [wav, json]}`。清理：删除服务目录下 `outputs/platform/` 中旧产物即可。

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 原创合成音乐嵌入 100 bit 水印 | [input.wav](public/samples/dual_encoder_unet_watermark/input.wav)（10 s / 48 kHz / 单声道 / 16-bit PCM） | [output.wav](public/samples/dual_encoder_unet_watermark/output.wav)（由上方 `POST /platform/process` 真实处理得到） | `watermark_mode=100bit` | 两段音频试听几乎无差异；本次处理 `embedding_snr_db=32.65`、`bit_accuracy_percent=100.0`（100 bit 全部盲读正确）；在页面点击“开始处理”会返回同样规格的 WAV 与新的 JSON 报告 |

离线基准结果（n=200，25 项攻击 × 3 数据集，主力单模型 `snr10`）与复现口径见 [验证摘要](docs/复现验证摘要.md)：

| 指标 | 论文 | 本组 | 差 |
| --- | --- | --- | --- |
| FMA 比特准确率 | 99.76% | 99.80% | +0.04 |
| GTZAN 比特准确率 | 99.77% | 99.92% | +0.15 |
| LibriSpeech 比特准确率 | 99.91% | 99.58% | −0.33 |
| FMA 嵌入 SNR | 32.41 dB | 32.50 dB | +0.09 |
| GTZAN 嵌入 SNR | 28.79 dB | 31.80 dB | +3.01 |

## 8. 验证与已知限制

- 实际执行过的测试：平台协议接口线上与本地实测通过（样例输入返回 100% 读回、SNR 32.65 dB，产物 wav/json 可下载且 CORS 头完整）；`/platform/health`、`/platform/weights/*` 可用；三份权重 SHA-256 已核对；75 项逐项对照中仅 2 项落后论文超过 1 点（LibriSpeech 雨声 −6.66、音量 0.1 −2.63）；前端 `npm test` 6/6 通过、`npm run build` 构建成功（Node 22.23.4 / vite 6.4.3）。
- 接口状态：线上 `http://124.70.99.251:8000` 为 HTTP 单进程常驻（systemd），无鉴权、无 HTTPS；若用 HTTPS 前端会触发混合内容限制，请使用本地 HTTP 前端或在前面加 HTTPS 反向代理。演示期间保持在线，答辩后视课程需要保留或下线。
- 已知限制：仅支持 16-bit PCM WAV；页面/接口只做干净信道嵌入与盲读，不暴露攻击参数；固定演示载荷（seed 0），不能自定义文本；无任务队列与并发控制，服务不自动清理结果文件。
- 复现相关的已知差距（如实说明）：LibriSpeech 雨声 93.19% vs 论文 99.85%（−6.66），已尝试真实噪声增广、频带限制、ReDS-real、SNR 余量扫描等均无实质提升，归因见[验证摘要](docs/复现验证摘要.md) §4；LibriSpeech 的 99.58% 来自混域训练版（测试说话人不重叠，非严格零样本），严格零样本版为 99.67 / 99.86 / 98.87；训练量 0.5–3.7 epoch 远小于论文 100 epoch，不声称复现到长训极限。
- 耗时与取消：10 s 音频约 2–5 秒（CPU 实例）；同步处理，前端取消会中断 HTTP 等待，但服务端可能仍在完成当前计算；无取消接口。

## 9. 附加文档

- [复现与验证摘要（实现改动、75 项对照、消融/长度、差距归因）](docs/复现验证摘要.md)
- [算法服务说明（环境、接口、模型在做什么、验证结果、限制）](algorithms/dual_encoder_unet_watermark/README.md)
- [平台原始说明（提交前的仓库 README 存档）](docs/平台原始说明_algorithm_research_frontend.md)
- [平台文档：算法接入规范](docs/算法接入规范.md) · [小组 README 模板](docs/小组README模板.md) · [算法提交指南](docs/算法提交指南.md) · [接入自查清单](docs/接入自查清单.md)
- [算法源码目录](algorithms/dual_encoder_unet_watermark/) · [方法配置](public/methods/dual_encoder_unet_watermark.json) · [样例目录](public/samples/dual_encoder_unet_watermark/)
