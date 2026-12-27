# A121 / A130 / A122：语音匿名化（三个独立项目）

| 信息 | 本组填写 |
| --- | --- |
| 组号 | A121 / A130 / A122（项目一 / 二 / 三） |
| 成员 | 朱芝瑶（学号后四位 1283，GitHub：zzy66-66）、刘思涵（学号后四位 3469，GitHub：13935788333） |
| 本组仓库与提交分支 | https://github.com/13935788333/algorithm_research_frontend/tree/group_21_submission |

本组提交 **3 个独立项目**，均在同一个 PR 与同一个 README 中列出：

| 序号 | 项目 / 方法 | 方法 ID | 线上接口 | 权重托管 |
| --- | --- | --- | --- | --- |
| 项目一 | Prosody Is Not Identity（韵律克隆） | `group_21_speaker_anon` | http://1.92.108.183:7860/process | [魔搭 prosody-cloning-anon](https://modelscope.cn/models/L13935788333/prosody-cloning-anon) |
| 项目二 | Stream-Voice-Anon（流式语音匿名化） | `group_21_stream_voice_anon` | http://1.92.108.183:8000/process | [魔搭 stream-voice-anon](https://modelscope.cn/models/L13935788333/stream-voice-anon) |
| 项目三 | GAN 语音说话人匿名化（GAN-based） | `gan_speaker_anonymization` | http://127.0.0.1:80/api/anonymize（本地/内网，需 GPU 服务器开机） | [百度网盘（提取码 573g）](https://pan.baidu.com/s/154pdUqhrw06cujLc6IgvQQ) |

---

# 项目一 · 方法一：韵律克隆（`group_21_speaker_anon`）

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | A121 |
| 选题名称 | Prosody Is Not Identity: A Speaker Anonymization Approach Using Prosody Cloning |
| 成员 | 刘思涵（GitHub：13935788333） |
| 方法 ID | `group_21_speaker_anon` |
| 本组仓库与提交分支 | https://github.com/13935788333/algorithm_research_frontend/tree/group_21_submission |

本组复现并工程化 Meyer 等人提出的「韵律克隆」说话人匿名化方法：在保留语音内容的前提下弱化说话人身份特征，用于语音隐私保护的主动防御。适用于单声道语音素材，目标是在可懂度基本不变的情况下降低说话人可识别性（提升原声→匿名的 EER）。

## 2. 论文与代码来源

- 论文：Meyer, S. 等. *Prosody Is Not Identity: A Speaker Anonymization Approach Using Prosody Cloning.* ICASSP 2023.
- baseline / 开源项目：`speaker-anonymization`（prosody_cloning 版）公开实现，包含 Voice-Privacy-Challenge-2020 相关代码。
- 本组算法代码与复现工程：https://github.com/13935788333/prosody-cloning-repro
- 第三方许可证与引用：保留上游仓库原有许可证与引用说明；本组仅用于课程复现与平台接入。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 复现韵律克隆匿名化全流程（ASR→音素级韵律归一化→说话人嵌入→GAN 匿名嵌入→韵律随机偏移→TTS 重合成） | 已完成 | 源码仓库 `code/` |
| 修复 GAN 输出未反归一化导致的失真 bug（`x = generated × std + mean`） | 已完成 | 源码仓库 `code/patches/fix_denormalization.patch` |
| 五档韵律偏移对比实验（off / none / 95,105 / 90,110 / 80,120） | 已完成 | 源码仓库 `results/csv`、`results/figures` |
| ASV / ASR 评测（EER、PER、WER、F0 相关、cosine 距离） | 已完成 | 源码仓库 `results/csv/*_summary.csv` |
| Gradio 演示服务部署 | 已完成 | 线上服务 http://1.92.108.183:7860 |
| 平台 `/process` HTTP 接口适配 | 已完成（已实测） | 见第 6、8 节接口说明 |

## 4. 输入、输出与参数

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 音频（wav / flac / mp3 等） | 是 | 单声道优先，≤50 MB |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `offset_mode` | select | 默认 `none`；可选 `off` / `none` / `95_105` / `90_110` / `80_120` | 5 档韵律偏移尺度，偏离 100 越多匿名化越强 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 匿名化语音 | WAV | 经韵律偏移与重合成后的匿名语音 |

## 5. 环境与安装

- 操作系统：Linux（Ubuntu 20.04+）/Windows；Python 3.10。
- 依赖：torch 2.4.0+cu124；ESPnet2（Branchformer ASR，音素级）；SpeechBrain（ECAPA-TDNN，ASV）；FastSpeech2 + HiFiGAN；FastAPI + uvicorn（平台接口适配）。
- 计算：建议 NVIDIA V100/A100 及以上；CPU 亦可运行但较慢。
- 依赖文件与安装脚本见源码仓库的 `reproduce/` 与 `code/` 目录。

安装示例（详见源码仓库）：

```bash
conda create -n anon python=3.10 -y
conda activate anon
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
# 其余依赖见源码仓库说明
```

### 5.1 模型权重下载（魔搭 ModelScope）

为保证本仓库轻量（GitHub 端不含任何大文件，仓库体积不变），约 1.5 GB 的模型权重单独托管在**魔搭社区（ModelScope）公开模型仓库**：

- 模型主页：**https://modelscope.cn/models/L13935788333/prosody-cloning-anon**

下载方式（任选其一）：

```bash
# 方式一：ModelScope SDK（推荐，自动放入 ./models）
pip install modelscope
python -c "from modelscope import snapshot_download; snapshot_download('L13935788333/prosody-cloning-anon', cache_dir='./models')"

# 方式二：Git LFS
git lfs install
git clone https://www.modelscope.cn/L13935788333/prosody-cloning-anon.git models
```

也可在模型主页「模型文件」中逐个手动下载。权重目录结构如下（下载后置于仓库 `models/` 下）：

```text
models/
├── anonymization/gan_style-embed/   # GAN 匿名嵌入权重（style-embed_wgan.pt、generated_vectors.pt、settings.json）
├── asr/asr_branchformer_tts-phn_en.zip   # ESPnet2 Branchformer 音素级 ASR
└── tts/                              # FastSpeech2_Multi、Aligner、HiFiGAN_combined、Embedding
```

### 5.2 教师版：如何独立运行 / 复现（完整跑通指南）

> 完整代码在源码仓库的 `code/speaker-anonymization/` 下，权重单独托管在魔搭（见 5.1）。下面分两种场景。

**场景 A｜只想看效果（零配置）**
直接访问本项目线上演示 `http://1.92.108.183:7860`（需算法服务器开机；重启后约 2–3 分钟加载模型）。

**场景 B｜在自己的 GPU 机器上独立运行 / 复现**

前提：Linux + NVIDIA GPU（≥8GB 显存即可，A100/V100 更快）、可联网、已装 conda。

第 0 步，取代码（后续命令都在此目录执行）：
```bash
git clone https://github.com/13935788333/prosody-cloning-repro.git
cd prosody-cloning-repro/code/speaker-anonymization
```

**路线 1（推荐：一键脚本，torch 1.13.1，自洽无需额外补丁）**
```bash
bash autodl/setup.sh   # 自动：建 conda 环境 anon + 装依赖 + 装 espeak-ng + 下模型(~1.1G) + 打 5 处代码补丁 + 下 LibriSpeech 准备 15 说话人
bash autodl/run.sh     # 自动：5 档偏移批量匿名化 + EER + F0 相关性 + PER
```
产物：`results/cosine_distance_summary.csv`、`results/evaluation_summary.csv`、`results/speech/` 下匿名 wav。若从 GitHub releases 下模型较慢/不通，改用 5.1 的魔搭权重（见下方“权重放置”）。

**路线 2（与论文数值一致：torch 2.4.0+cu124）**
环境按 `reproduce/env.txt` 安装（torch 2.4.0+cu124、espnet 202402、speechbrain 1.0.0、phonemizer 3.1.1、nltk 3.8.1 等）；此外**必须手动打 3 处 torch2.4 兼容补丁**（改的是已安装的 site-packages，不在本仓库代码里）：
1. `espnet/nets/batch_beam_search.py` 的 `_batch_select`：给下标张量加 `.cpu()`；
2. `speechbrain/pretrained/fetching.py`：`cached_download` 改为 `hf_hub_download`；
3. `speechbrain/nnet/CNN.py`：`F.pad(..., mode="reflect")` 用 try-except 降级为 `constant`。
然后仍执行 `python autodl/patch.py`（5 处代码 bug），再按 `reproduce/README.md` 运行 `run_batch.py` / `evaluate_offsets.py` 等。

**仅跑 Web 演示**
```bash
python gradio_app.py --host 0.0.0.0 --port 7860 --gpu 0
```

**权重放置（关键）**
代码用相对路径读取 `models/anonymization`、`models/asr`、`models/tts`，务必让这三个目录直接位于 `code/speaker-anonymization/models/` 下：
```bash
cd code/speaker-anonymization
git clone https://www.modelscope.cn/L13935788333/prosody-cloning-anon.git /tmp/anon-models
mkdir -p models
cp -r /tmp/anon-models/anonymization /tmp/anon-models/asr /tmp/anon-models/tts models/
```

**常见坑速查**

| 现象 | 原因与处理 |
| --- | --- |
| import espnet / speechbrain 报错 | 走了路线 2 却漏打 3 处 torch2.4 补丁；或改走路线 1（torch 1.13.1） |
| 报错找不到 `models/...` | 权重没放到 `code/speaker-anonymization/models/{anonymization,asr,tts}` |
| 找不到某个评测脚本 | 部分评测脚本在 `code/scripts/`，需 `cd code/scripts` 或补路径 |
| phonemizer/espeak 相关报错 | 未装系统包：`apt-get install -y espeak-ng` 并设 `PHONEMIZER_ESPEAK_LIBRARY` |
| 输出静音 / 嗡嗡声 | 用了未反标准化的 GAN 向量；请用本组提供的 `style-embed_wgan_generated_vectors.pt`（已反标准化），勿用 `.bak` |
| 显存/内存 OOM | 至少 8GB 显存；ECAPA 批量 encode 需较充足内存 |

## 6. 启动与运行

1. 算法服务：已部署于 `http://1.92.108.183:7860`，对外提供 `POST /process`（multipart 字段：`audio` 文件、`method_id`、`parameters` JSON 字符串；返回 `artifacts` JSON），已实测通过；根路径 `/` 保留 Gradio 演示界面。服务由 systemd 单元 `speech-anon` 常驻，开机自启。
2. 前端：克隆本组 Fork 后执行 `npm install && npm run dev`，在「方法集合」中找到「说话人匿名化（韵律克隆）」。
3. 第一次运行：使用样例 `1089_original.flac`，参数 `offset_mode=80_120`。
4. 结果：匿名化 WAV 可在页面预览与下载。

算法配置文件：[`public/methods/group_21_speaker_anon.json`](public/methods/group_21_speaker_anon.json)

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 1089 说话人匿名化 | [1089_original.flac](public/samples/group_21_speaker_anon/1089_original.flac) | [1089_anon_80-120.wav](public/samples/group_21_speaker_anon/1089_anon_80-120.wav) | offset_mode=80_120 | 说话人身份被弱化，语音内容基本可懂 |

## 8. 验证与已知限制

- 实际执行过的测试：五档偏移下，原声→匿名的 EER 约 36.7%–43.3%，PER≈3%，Whisper WER≈0%，F0 Pearson 相关 0.83→0.71，cosine 距离≈1.47。
- 接口状态：`/process` 已部署并实测通过（`http://1.92.108.183:7860/process`，HTTP）；本地 `http://localhost` 前端可直接调用，公网 HTTPS 页面调用时需 HTTPS 反向代理。
- 已知限制：极端偏移下自然度下降；当前接口为同步返回，暂不支持异步任务轮询；算法运行需算法服务器开机（GPU 常驻服务，重启后约 2–3 分钟完成模型加载）。
- 取消请求行为：前端中断后，服务端任务处理与文件清理由算法服务侧实现。

## 9. 附加文档

- [源码与复现工程](https://github.com/13935788333/prosody-cloning-repro)
- [算法代码与接口说明](algorithms/group_21_speaker_anon/README.md)
- [模型权重（魔搭 ModelScope）](https://modelscope.cn/models/L13935788333/prosody-cloning-anon)

---

# 项目二 · 方法二：Stream-Voice-Anon 流式语音匿名化（`group_21_stream_voice_anon`）

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | A130 |
| 选题名称 | Stream-Voice-Anon: Enhancing Utility of Real-Time Speaker Anonymization via Neural Audio Codec and Language Models |
| 成员 | 刘思涵（GitHub：13935788333） |
| 方法 ID | `group_21_stream_voice_anon` |
| 线上接口 | http://1.92.108.183:8000（原生 `/anonymize` + 平台 `/process`） |
| 本组仓库与提交分支 | https://github.com/13935788333/algorithm_research_frontend/tree/group_21_submission |

本组复现并工程化了 Stream-Voice-Anon 流式语音匿名化方法：在「神经音频编解码器 + 自回归语言模型」的流式音色转换框架上，对说话人嵌入做 alpha 加权随机化，在保留语音内容的同时降低说话人可辨识度，是一个可实时、可控强度的主动防御式语音匿名化方法。

## 2. 论文与代码来源

- 论文：*Stream-Voice-Anon: Enhancing Utility of Real-Time Speaker Anonymization via Neural Audio Codec and Language Models*（arXiv:2601.13948）。
- 上游项目：StreamVoiceAnon Plus v0.2.0（含 `dual_ar_delay_0_8.pth`、`campplus_cn_common.bin` 等权重）。
- 本组算法代码与复现工程：https://github.com/13935788333/stream-voice-anon
- 第三方许可证与引用：保留上游仓库原有许可证与引用说明；本组仅用于课程复现与平台接入。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 复现流式音色转换 + alpha 加权说话人嵌入随机化匿名化 | 已完成 | `algorithms/group_21_stream_voice_anon/`、源码仓库 |
| alpha 梯度与多参考对比实验（α∈0.8/0.6，多参考 max 融合） | 已完成 | `experiments/`、`figures/` |
| 指标评测（SECS / EER / WER / RTF / delay） | 已完成 | `compute_metrics.py`、`measure_stream.py` |
| FastAPI `/anonymize`（返回二进制 wav）+ `/health` 原生服务 | 已完成 | 线上服务 http://1.92.108.183:8000 |
| 平台 `/process` JSON 契约适配（`platform_adapter.py`） | 已完成（已实测） | 见第 6、8 节接口说明 |

## 4. 输入、输出与参数

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `src` | 音频（wav / mp3 等） | 是 | 源音频（要被匿名化），≤25 MB |
| `ref` | 音频 | 否 | 参考音色来源；不传则用服务端默认参考 |
| `ref2` / `ref3` | 音频 | 否 | 多参考音色（可选） |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `alpha` | number | 默认 `0.8`；范围 `0–1`，步长 `0.05` | 匿名化强度，越小越强；1.0 为纯音色转换（无匿名化），0.0 近似随机噪声，明显拐点约 0.7 |
| `delay` | integer | 默认 `2`；范围 `0–8` | 流式延迟（帧）；演示建议 ≥2，`delay=0` 配 `torch.compile` 会触发约 30s 重编译 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 匿名化语音 | WAV（44.1 kHz / 单声道 / 16-bit） | 向参考音色靠拢、源说话人身份被削弱的匿名语音 |

## 5. 环境与安装

- 操作系统：Linux（Ubuntu 20.04+）；Python 3.10；CUDA 12.x。
- 依赖：StreamVoiceAnon Plus v0.2.0（神经音频编解码器 + AR 语言模型）、CAMPPlus 说话人嵌入、FastAPI + uvicorn。
- 计算：需 GPU（CUDA）推理；模型权重约 1.45 GB。
- API/部署额外依赖：`fastapi`、`uvicorn[standard]`、`python-multipart`、`paramiko`（见 `algorithms/group_21_stream_voice_anon/requirements-api.txt`）。

安装示例：

```bash
conda create -n sva python=3.10 -y
conda activate sva
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r algorithms/group_21_stream_voice_anon/requirements-api.txt
# 模型权重见 5.1
```

### 5.1 模型权重下载（魔搭 ModelScope）

为保证本仓库轻量（GitHub 端不含任何大文件，仓库体积不变），约 1.45 GB 的 5 个权重单独托管在**魔搭社区（ModelScope）公开模型仓库**：

- 模型主页：**https://modelscope.cn/models/L13935788333/stream-voice-anon**

下载到 `pretrained_checkpoints/`（任选其一）：

```bash
# 方式一：ModelScope SDK（推荐）
pip install modelscope
modelscope download --model L13935788333/stream-voice-anon --local_dir pretrained_checkpoints

# 方式二：Git LFS
git lfs install
git clone https://www.modelscope.cn/L13935788333/stream-voice-anon.git pretrained_checkpoints
```

5 个权重文件如下（均位于仓库根目录，下载后直接得到完整 `pretrained_checkpoints/`）：

```text
pretrained_checkpoints/
├── dual_ar_delay_0_8.pth                          # 主匿名化模型（570.4 MB）
├── asr_s2s_bsq_8192_causal_down_whisper.pth       # 语义/ASR 编码（589.9 MB）
├── firefly-gan-vq-fsq-8x1024-21hz-generator.pth   # 声码器（179.8 MB）
├── spark_speaker_encoder.pth                       # 说话人编码（53.8 MB）
└── campplus_cn_common.bin                          # CAMPPlus 说话人嵌入（26.7 MB）
```

### 5.2 教师版：如何独立运行 / 复现（完整跑通指南）

> 完整代码在源码仓库 `13935788333/stream-voice-anon`；权重单独托管在魔搭（见 5.1）。下面分两种场景。

**场景 A｜只想看效果（零配置）**
直接访问本项目线上服务 `http://1.92.108.183:8000/docs`（OpenAPI 交互页）或 `http://1.92.108.183:8000/health`（需算法服务器开机；冷启动约 2–3 分钟加载权重）。

**场景 B｜在自己的 GPU 机器上独立运行 / 复现**

前提：Linux + NVIDIA GPU（≥16GB 显存）、可联网、已装 conda。

第 0 步，取代码（后续命令都在此目录执行）：
```bash
git clone https://github.com/13935788333/stream-voice-anon.git
cd stream-voice-anon
```

**第 1 步，准备权重（魔搭）**
```bash
pip install modelscope
modelscope download --model L13935788333/stream-voice-anon --local_dir pretrained_checkpoints
```

**第 2 步，安装依赖（含上游推理包 `streamvoiceanonplus`）**

> 关键：`cloud/api/app.py`（以及根目录 `app.py`）依赖上游推理包 `streamvoiceanonplus`（`from streamvoiceanonplus.legacy import InferenceWrapper`）。只装 torch 与 `requirements-api.txt` 不够，必须额外克隆上游 `Plachtaa/StreamVoiceAnon` 并 `pip install --no-deps .`，否则会 `ModuleNotFoundError: streamvoiceanonplus`。

```bash
conda create -n sva python=3.10 -y && conda activate sva
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
# 取上游推理代码并安装为本机包（提供 streamvoiceanonplus）
git clone --depth 1 https://github.com/Plachtaa/StreamVoiceAnon.git
pip install -r StreamVoiceAnon/environment/requirements-inference.txt
( cd StreamVoiceAnon && pip install --no-deps . )
# 平台 API 额外依赖
pip install -r algorithms/group_21_stream_voice_anon/requirements-api.txt
```

**第 3 步，启动服务**
```bash
# 确认第 1 步权重已解到 pretrained_checkpoints/（5 个文件）
uvicorn cloud/api/app:app --host 0.0.0.0 --port 8000
# 或直接：python -m uvicorn app:app --host 0.0.0.0 --port 8000
# 也可一键：bash cloud/api/deploy.sh（clone→venv→torch→推理依赖→API 依赖→下模型→放 app.py→nohup 启动→健康检查）
```

**第 4 步，冒烟测试**
```bash
curl -sS http://127.0.0.1:8000/health
curl -sS -X POST http://127.0.0.1:8000/anonymize \
  -F "src=@test_waves/azuma_0.wav" -F "alpha=0.8" -F "delay=2" -o anon.wav
```

**平台 `/process` 接口（对接课程平台时）**
在 `app.py` 末尾接入 `platform_adapter.py`（复用已加载的 `wrapper`，避免二次占显存），并设 `PUBLIC_BASE_URL`：
```python
from platform_adapter import register_platform_routes
register_platform_routes(app, lambda: wrapper, DEFAULT_REF)
```

**常见坑速查**

| 现象 | 原因与处理 |
| --- | --- |
| `ModuleNotFoundError: streamvoiceanonplus` | 未安装上游推理包 | 按第 2 步克隆 `Plachtaa/StreamVoiceAnon` 并 `pip install --no-deps .` |
| `/process` 返回 404 | 未接入 `platform_adapter` 或未重启 | 确认 `app.py` 末尾两行并重启服务 |
| `/process` 返回 503 `model not loaded` | 模型还在加载 | 等 2–3 分钟，`/health` 的 `model_loaded` 变 true |
| 返回 url 是相对路径 `/platform_files/...` | 未设 `PUBLIC_BASE_URL` | 设置后重启 |
| 上传 wav 报 400 alpha/delay | 参数越界 | alpha∈[0,1]，delay∈[0,8] |
| 首次推理很慢（~30s） | `delay=0` 配 `torch.compile` 触发重编译 | 用 `delay≥2`，或 `COMPILE=0` 关闭编译 |
| `Address already in use` | 端口被占 | 停旧进程或换端口 |

## 6. 启动与运行

1. 算法服务：已部署于 `http://1.92.108.183:8000`，原生提供 `POST /anonymize`（form：`src`/`ref` 文件 + `alpha`/`delay`，返回二进制 `audio/wav`）、`GET /health` 与 `/docs`；平台契约由 `POST /process` 提供（multipart：`src`（+`ref`/`ref2`/`ref3`）+ `method_id` + `parameters` JSON → `artifacts` JSON）。服务由 systemd 单元 `sva-api` 常驻，开机自启。
2. 前端：克隆本组 Fork 后执行 `npm install && npm run dev`，在「方法集合」中找到「流式语音匿名化（Stream-Voice-Anon）」。
3. 第一次运行：使用样例 `input.wav`（源）+ `reference.wav`（参考），参数 `alpha=0.8`、`delay=2`。
4. 结果：返回 JSON 中的匿名化 WAV 链接可在页面预览与下载。

算法配置文件：[`public/methods/group_21_stream_voice_anon.json`](public/methods/group_21_stream_voice_anon.json)

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 带参考音色的匿名化（azuma_0 源 / trump_0 参考） | [input.wav](public/samples/group_21_stream_voice_anon/input.wav) | [output.wav](public/samples/group_21_stream_voice_anon/output.wav) | alpha=0.8, delay=2 | 音色向参考靠拢，源说话人身份被削弱 |

## 8. 验证与已知限制

- 实际执行过的指标：SECS（参考）0.769→0.696、SECS（源）0.426/0.438、多参考 max 0.607→0.425、EER 0.388/0.380、WER 0.106→0.132（基线 0.078）、RTF 0.162（约 8.6× 实时）。
- 接口状态：原生 `/anonymize` 已部署并实测；平台 `/process` 已接入 `platform_adapter.py` 并**从公网实测通过**（POST → 返回 JSON → 下载 wav 全链路）。
- 已知限制：`alpha` 越小匿名越强但自然度/可懂度会下降（拐点约 0.7）；EER 未达随机猜测天花板（n_same=8，仅作趋势参考）；`delay=0` 配 `torch.compile` 首次约 30s 重编译，不建议；`X-API-Key` 仅保护 `/anonymize`，`/process` 由平台网关侧管控。

## 9. 附加文档

- [源码与复现工程](https://github.com/13935788333/stream-voice-anon)
- [算法代码与接口说明](algorithms/group_21_stream_voice_anon/README.md)
- [方法配置文件](public/methods/group_21_stream_voice_anon.json)
- [模型权重（魔搭 ModelScope）](https://modelscope.cn/models/L13935788333/stream-voice-anon)

---

# 项目三 · 方法三：GAN 语音说话人匿名化（`gan_speaker_anonymization`）

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | A122 |
| 选题名称 | 基于生成对抗网络的语音匿名化（Anonymizing Speech with Generative Adversarial Networks to Preserve Speaker Privacy） |
| 成员 | 朱芝瑶（学号后四位 1283，GitHub：zzy66-66）、刘思涵（学号后四位 3469） |
| 方法 ID | `gan_speaker_anonymization` |
| 本组仓库与提交分支 | https://github.com/zzy66-66/algorithm_research_frontend/tree/group_gan_speaker_anonymization |
| 课程仓库提交版本 | `e4272d6af23cdf4895b1a8400fc8548ab9692bfc` |

本组复现并工程化了 Meyer 等人提出的 GAN 语音说话人匿名化方法：对输入语音提取**音素序列（ASR）**与**说话人向量（x-vector + ECAPA-TDNN 拼接）**，用训练好的 **Wasserstein GAN** 生成自然但人造的目标说话人向量；若目标向量与原说话人向量的余弦距离足够大（≥0.3），则以该目标音色与音素序列驱动 **FastSpeech2 + HiFiGAN** 重新合成语音，得到匿名版本。属于语音隐私保护的主动防御类方法，输出 48 kHz WAV。

## 2. 论文与代码来源

- 论文：Meyer, S. 等. *Anonymizing Speech with Generative Adversarial Networks to Preserve Speaker Privacy.* SLT 2022（arXiv:2210.07002）。
- 原始算法仓库：https://github.com/DigitalPhonetics/speaker-anonymization
- 原始基线提交：`e494e84`
- FastSpeech2 文本特征维度兼容补丁：`1912a835c4b3de20f5190797e684f10aa45a76d9`
- 本组算法代码与复现工程：`algorithms/gan_speaker_anonymization/`
- 第三方许可证与引用：保留上游仓库原 LICENSE（IMS Stuttgart, University of Stuttgart）；本组仅用于课程复现与平台接入。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 复现 ASR 音素识别 → 说话人向量提取 → WGAN 目标说话人向量选择 → FastSpeech2 合成 → HiFiGAN 声码器全流程 | 已完成 | `algorithms/gan_speaker_anonymization/inference/`、`anonymization/` |
| 适配课程平台的 FastAPI 上传接口（WAV 校验、任务编号、结果 JSON、音频下载地址、artifacts 返回结构） | 已完成 | `algorithms/gan_speaker_anonymization/api/app.py` |
| 课程前端适配代码、方法 JSON、方法索引与一对真实输入/输出样例 | 已完成 | `public/methods/gan_speaker_anonymization.json`、`public/samples/gan_speaker_anonymization/` |
| 批量评测脚本、评测结果整理与运行说明 | 已完成 | `batch_anonymize_eval*.py`、`evaluate_*.py`、`make_result_summary.py` |
| FastSpeech2 文本特征维度兼容补丁 | 已完成 | 见第 2 节补丁提交 |
| 模型权重/原始数据集/生成音频/压缩包/日志/缓存/备份均不入库 | 已完成 | `.gitignore`；权重下载方式、提取码、大小、SHA256 见 5.1 |

## 4. 输入、输出与参数

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `input_file` | 音频（`.wav`） | 是 | 仅接受 `.wav`；单文件 ≤100 MB；同时兼容旧字段 `file` |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `parameters` | JSON 字符串 | 默认 `{}` | 当前演示接口无额外算法调节参数；传入内容会记录在结果 JSON 的 `received_parameters` 中 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| 匿名语音 | WAV（48000 Hz） | 匿名化后的语音，服务端文件名 `utt1.wav` |
| ASR 音素 | JSON 字段 `asr_phonemes` | 识别得到的音素序列 |
| 处理报告 | `result.json` | 任务信息、原始/输出音频信息、参数与音素 |

接口限制：缺少音频字段、`parameters` 非法 JSON、文件无法解码返回 **400**；文件超过大小限制返回 **413**；模型尚未加载完成返回 **503**。

## 5. 环境与安装

- 操作系统：Ubuntu 22.04；Python 3.10；CUDA 11.4；Conda 环境 `gan-anon`。
- 依赖：`torch`、`soundfile`、`huggingface_hub`、`fastapi`、`uvicorn`（见 `algorithms/gan_speaker_anonymization/requirements.txt`）。
- 计算：依赖 GPU 推理与本地权重（约 1.5 GB）。

### 5.1 模型权重下载（百度网盘）

模型权重、原始数据集与生成音频均不提交到 Git；完整权重单独托管在百度网盘：

- 文件名：`speaker_anonymization_weights.tar`（约 **1.5 GB**）
- 链接：<https://pan.baidu.com/s/154pdUqhrw06cujLc6IgvQQ>　提取码：`573g`
- SHA256：`9252d9e6383cd23bb54fffff9d338d1887936c9792af07653b3582a0b512410`

下载后解压到算法目录的 `models/`：

```bash
cd algorithms/gan_speaker_anonymization
mkdir -p models
tar -xf speaker_anonymization_weights.tar -C models
```

### 5.2 教师版：如何独立运行 / 复现（完整跑通指南）

**场景 A｜只想看效果**：访问服务所在 GPU 服务器的 `/docs`（OpenAPI 交互页）或 `/health`。注意：该服务部署在华为云 GPU 机器上，**不是免部署的常驻在线服务**，服务器关机后需重新启动 Uvicorn 并再次验证健康检查。

**场景 B｜在自己的 GPU 机器上独立运行 / 复现**

前提：Linux + NVIDIA GPU + CUDA 11.4 + Conda + 可联网。

第 0 步，取代码：
```bash
git clone https://github.com/zzy66-66/algorithm_research_frontend.git
cd algorithm_research_frontend
```

第 1 步，准备权重（百度网盘，见 5.1），解压到 `algorithms/gan_speaker_anonymization/models/`。

第 2 步，安装依赖并启动服务：
```bash
source /data/miniconda3/etc/profile.d/conda.sh
conda activate gan-anon
export HF_ENDPOINT=https://hf-mirror.com
cd algorithms/gan_speaker_anonymization
uvicorn api.app:app --host 0.0.0.0 --port 80
```

第 3 步，冒烟测试：
```bash
curl -sS http://127.0.0.1/health
curl -X POST http://127.0.0.1/api/anonymize \
  -F input_file=@input.wav -F parameters='{}'
```

**常见坑速查**

| 现象 | 原因与处理 |
| --- | --- |
| `/health` 的 `model_loaded` 为 false | 权重未解压到 `models/` 或模型仍在加载 | 确认权重路径，等待加载完成 |
| 返回 503 `models are not loaded yet` | 服务刚启动尚未完成加载 | 稍后重试 |
| 返回 400 `only .wav files are accepted` | 上传了非 wav 文件 | 转成 wav 再传 |
| 返回 413 | 文件超过 100 MB | 压缩/切分音频 |
| 前端 HTTPS 页面调用 HTTP 接口报错 | 浏览器混合内容策略 | 用 HTTP 页面访问或配置 HTTPS 反代 |

## 6. 启动与运行

1. 算法服务：`uvicorn api.app:app --host 0.0.0.0 --port 80`，原生提供 `GET /health`、`POST /api/anonymize`（form：`input_file`（或旧字段 `file`）+ `parameters` JSON → 返回 `artifacts`、`output_audio_url`、`result_json_url`）、`GET /outputs/{task_id}/output.wav`、`GET /outputs/{task_id}/result.json`。
2. 前端：克隆本组 Fork 后执行 `npm install && npm run dev`，在「方法集合」中找到「GAN 语音说话人匿名化」。
3. 第一次运行：使用样例 `input.wav`，`parameters` 留空（`{}`）。
4. 结果：返回 JSON 的 `artifacts[0].url` 指向匿名化 WAV，可在页面预览与下载。
5. **接口地址说明**：方法配置中的 `adapter.endpoint` 为服务本地地址 `http://127.0.0.1:80/api/anonymize`；当 GPU 服务器开机并提供公网/内网地址时，需将该 endpoint 替换为实际服务器访问地址。

算法配置文件：[`public/methods/gan_speaker_anonymization.json`](public/methods/gan_speaker_anonymization.json)

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 长句语音匿名化样例（LibriSpeech 长句片段） | [input.wav](public/samples/gan_speaker_anonymization/input.wav) | [output.wav](public/samples/gan_speaker_anonymization/output.wav) | `{}` | 输入/输出语音内容基本一致；输出可正常播放、采样率 48000 Hz；说话人音色明显变化；ASR 音素、WER 与说话人向量相似度和评测记录一致 |

## 8. 验证与已知限制

- 实际执行过的评测（小样本，9 条可辨样本、47 个参考词、累计编辑距离 10）：全局 WER **0.2128**，样本平均 WER **0.1995**，其中 5 条样本 WER 为 0；输入与匿名输出的说话人向量余弦相似度均值 **0.475859**，余弦距离约 **0.524141**。
- 接口状态：`/health` 历史健康检查曾返回 `{"status":"ok","cuda_available":true,"model_loaded":true}`；**服务器重新开机后需重新启动 Uvicorn 并再次验证**。
- 已知限制：依赖华为云 GPU 环境与本地权重，不是免部署即可访问的在线服务；服务器关机后服务不会自动恢复，关机后公网接口状态尚未重新验证；评测样本有限，WER 与说话人向量相似度不能完全代表自然度、隐私保护强度或正式说话人验证指标（非正式 EER/GVD/MOS）；未重新核验的扩展指标未写入本 README；当前接口主要用于单条 WAV 演示，批量任务通过评测脚本执行；若课程前端为 HTTPS 页面访问 HTTP 接口，可能受浏览器混合内容策略限制。

## 9. 附加文档

- [原始算法仓库](https://github.com/DigitalPhonetics/speaker-anonymization)
- [算法代码与接口说明](algorithms/gan_speaker_anonymization/README.md)
- [方法配置文件](public/methods/gan_speaker_anonymization.json)
- [模型权重（百度网盘，提取码 573g）](https://pan.baidu.com/s/154pdUqhrw06cujLc6IgvQQ)
- [本组 Fork 仓库与提交分支](https://github.com/zzy66-66/algorithm_research_frontend/tree/group_gan_speaker_anonymization)
