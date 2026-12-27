# A076 抗裁剪音频水印部分复现

> **下载后运行**：请选择 `group_a076_submission` 分支，先按 [本机验收步骤](docs/A076_LOCAL_RUN.md) 启动后端，再运行 `npm ci`、`npm run dev:local`。本机模式无需云服务器在线。安装、构建和现有功能的自动检查见 [Actions](https://github.com/VitaminC-123/algorithm_research_frontend/actions/workflows/a076-check.yml)。

## 1. 项目简介

本项目选择 IEEE Transactions on Information Forensics and Security（TIFS）2023 年论文：

**M-Sequences and Sliding Window Based Audio Watermarking Robust Against Large-Scale Cropping Attacks**

DOI：10.1109/TIFS.2023.3236456

项目目标是实现一个能够在音频遭受一定程度裁剪后，仍然检测并恢复水印信息的音频水印系统，并将算法接入课程算法研究平台。

本项目属于对原论文的**部分复现**。当前实现主要验证无额外干扰的音频裁剪场景，使用原始音频和配套密钥辅助恢复水印。

## 2. 小组分工

本项目由两名成员合作完成。

| 成员 | 主要工作 |
|---|---|
| 成员 A：郑美芳（1820241093）| 音频裁剪实验设计与测试、实验数据整理、结果分析、课程前端接入与联调、项目文档整理 |
| 成员 B：代欣怡（1120243647）| 简化算法实现、音频水印嵌入与提取、裁剪定位与恢复、HTTP API 开发、云端部署及接口验证 |

## 3. 算法实现

### 3.1 主要功能

当前系统支持以下操作：

- **Embed（水印嵌入）**：将二值水印嵌入原始 WAV 音频，生成带水印音频及配套密钥。
- **Extract（水印提取）**：根据原始音频、裁剪后的带水印音频和配套密钥，定位有效片段并恢复水印。
- **结果报告**：返回匹配片段数量、提取比特数、错误比特数及 BER 等信息。

### 3.2 技术方案

当前实现主要采用以下技术：

- 三层 Haar DWT（离散小波变换）。
- 路径图 GBT 与 SVD（奇异值分解）。
- 混沌水印预处理。
- 基于原始波形归一化相关和 FFT 搜索的裁剪定位。
- 使用 M 序列恢复缺失的水印位置。

当前实现与论文中的部分特征匹配和滑动搜索策略存在差异，因此不能视为对原论文算法的完整复现。

## 4. 实验设计与结果

### 4.1 实验环境

| 项目 | 配置 |
|---|---|
| 原始音频时长 | 30 秒 |
| 采样率 | 44,100 Hz |
| 声道 | 单声道 |
| 音频格式 | WAV，PCM 16-bit |
| 水印尺寸 | 64 × 64 |
| 水印总比特数 | 4096 bits |

### 4.2 实验方案

本实验采用六种音频裁剪情况，测试系统在不同音频保留位置和保留长度下的水印提取与恢复能力。

具体测试方案如下：

| 测试编号 | 测试情况 | 音频保留范围 | 保留时长 |
|---|---|---|---|
| T01 | 未裁剪音频 | 0–30 s | 30 s |
| T02 | 删除音频开头 10 s | 10–30 s | 20 s |
| T03 | 删除音频结尾 10 s | 0–20 s | 20 s |
| T04 | 仅保留中间部分 | 10–20 s | 10 s |
| T05 | 仅保留开头部分 | 0–10 s | 10 s |
| T06 | 仅保留结尾部分 | 20–30 s | 10 s |

其中，T01 用于测试完整音频下的水印提取情况；T02 和 T03 用于测试删除音频开头或结尾 10 s 后的水印提取与恢复情况；T04–T06 用于测试只保留部分音频时的水印恢复能力。

每种情况下，系统均执行水印提取与恢复，并将最终恢复的水印与原始参考水印进行比较，统计错误比特数和 BER。

### 4.3 实验结果

六组实验的水印提取结果如下：

| 测试编号 | 匹配片段数 | 直接提取比特数 | 最终恢复比特数 | 错误比特数 | BER |
|---|---:|---:|---:|---:|---:|
| T01 | 128 | 4096 | 4096 | 0 | 0.0 |
| T02 | 84 | 2688 | 4096 | 0 | 0.0 |
| T03 | 86 | 2752 | 4096 | 0 | 0.0 |
| T04 | 42 | 1344 | 4096 | 0 | 0.0 |
| T05 | 43 | 1376 | 4096 | 0 | 0.0 |
| T06 | 41 | 1312 | 4096 | 0 | 0.0 |

六种测试情况下，直接提取的比特数会随着音频保留长度和位置的变化而不同。实验结果表明，六组实验中实际提取并参与比较的比特均未出现错误，BER 均为 0.0。

此外，系统利用 M 序列恢复缺失的水印位置。因此，直接提取的比特数与最终恢复的水印总比特数并不相同。系统将恢复后的水印与原始参考水印进行比较，并计算错误比特数和 BER。

### 4.4 实验分析

实验结果表明，在本次测试的无额外干扰裁剪场景下，即使音频只保留原始时长约三分之一的部分片段（10 秒），系统仍能够通过直接提取和水印恢复机制，恢复完整的 4096 位水印。

在六种测试情况下，最终恢复的水印均与原始参考水印一致，错误比特数为 0，BER 均为 0.0。

这说明当前实现对本次测试的音频裁剪方式具有一定的鲁棒性，尤其是在只保留音频中间、开头或结尾部分的情况下，仍能完成水印恢复。

### 4.5 实验局限性

目前实验主要使用合成音频样本，测试范围集中在无额外干扰的音频裁剪操作。虽然六种测试情况下均成功恢复了完整水印，但实验范围仍然有限。

以下场景尚未完成充分验证：

- 噪声干扰。
- 音频压缩。
- 重采样。
- 播放速度变化。
- 不同真实音频内容下的性能表现。

此外，当前实现属于对原论文方法的部分复现，在算法结构和实验范围上与原论文仍存在差异。因此，当前实验结果不能完全代表原论文方法的性能，也不能说明系统能够抵抗所有类型的音频攻击。

后续可以通过增加真实音频样本和不同干扰条件下的测试，进一步评估系统的鲁棒性。

## 5. 课程平台接入与测试

### 5.1 前端接入

本项目已将 A076 方法接入课程提供的算法研究平台前端的本地 Fork。

主要接入内容包括：

- `public/methods/a076_audio_watermark.json`：A076 方法配置，定义算法输入项、参数及 API 接口信息。
- `public/methods/index.json`：方法目录索引，用于将 A076 添加到课程平台的方法列表中。
- `public/samples/a076_audio_watermark/`：实验样例，包括原始音频、带水印音频和原始水印数据。
- `algorithms/a076_audio_watermark/`：算法源代码、接口服务、部署文件及实验结果。

前端根据方法配置自动生成输入区域和参数表单，并通过 HTTP API 调用云端算法服务，实现音频水印嵌入（Embed）和提取（Extract）。

用户可以通过课程平台上传音频及相关数据，执行算法处理，并下载处理结果和实验报告。

### 5.2 云端 API

成员 B 已将算法服务部署至华为云 Ubuntu 22.04 环境，并通过 HTTP API 提供水印嵌入和提取功能。

- 服务健康检查（GET）：`http://119.3.211.76:8000/health`
- 算法处理接口（POST）：`http://119.3.211.76:8000/process`
- Method ID：`a076_audio_watermark`

其中，`/health` 用于检查服务运行状态，`/process` 用于接收音频文件及相关参数，并执行水印嵌入或提取操作。 这两个地址是算法接口，不是完整网页入口。调用本组云端服务时，在项目根目录运行 `npm ci` 和 `npm run dev`，打开终端显示的网页地址即可；此方式无需本机启动 Python 服务，但需先确认云端健康接口可访问。部署与联调情况见上述历史记录，当前可用性以实际访问为准。

当前 API 使用 HTTP，尚未配置 HTTPS。若课程平台前端通过 HTTPS 访问，则需要进一步配置 HTTPS 接口，以满足浏览器的安全访问要求。

### 5.3 联调结果

**（1）2026 年 12 月 6 日：网站基础功能联调**

截至 2026 年 12 月 6 日，已完成以下测试：

| 测试项目 | 结果 |
|---|---|
| A076 方法列表显示 | 通过 |
| A076 方法详情显示 | 通过 |
| 音频水印嵌入 Embed | 通过 |
| 音频水印提取 Extract | 通过 |
| 提取结果与参考水印比较 | BER = 0 |
| 手机热点网络下访问前端 | 通过 |
| 手机端 Embed / Extract 操作 | 通过 |
| `npm test` | 6/6 通过 |
| `npm run build` | 通过 |

本次网页联调中，系统成功完成水印嵌入、结果下载、再次上传及水印提取流程。

相关测试截图和结果文件保存在：

`results/integration_test_2026-12-06/`

该目录包含方法列表、方法详情、嵌入成功、提取成功的截图，以及提取报告和恢复结果。

**（2）2026 年 12 月 13 日：六种音频裁剪情况测试**

在完成基础网页联调后，进一步通过课程网站对六种音频裁剪情况进行了测试，检查不同音频保留位置和保留时长下的水印提取与恢复能力。

测试结果如下：

| 测试编号 | 匹配片段数 | 直接提取比特数 | 最终恢复比特数 | 错误比特数 | BER |
|---|---:|---:|---:|---:|---:|
| T01 | 128 | 4096 | 4096 | 0 | 0.0 |
| T02 | 84 | 2688 | 4096 | 0 | 0.0 |
| T03 | 86 | 2752 | 4096 | 0 | 0.0 |
| T04 | 42 | 1344 | 4096 | 0 | 0.0 |
| T05 | 43 | 1376 | 4096 | 0 | 0.0 |
| T06 | 41 | 1312 | 4096 | 0 | 0.0 |

六种测试情况下，系统最终均恢复了完整的 4096 位水印，与原始参考水印比较后，错误比特数均为 0，BER 均为 0.0。

相关测试数据和分析报告保存在：

`algorithms/a076_audio_watermark/website_tests/`

该目录包含六组测试 JSON 文件、实验结果汇总表 `website_test_results.csv` 和实验报告 `website_test_report.md`。

以上结果表明，当前网站集成实现能够完成水印嵌入、提取及本次六种音频裁剪情况下的水印恢复测试。

## 6. 项目运行方式

### 6.1 前端运行

运行环境：Node.js 22 或更新的 LTS 版本。

在项目根目录打开 PowerShell：

```powershell
npm ci
npm run dev:local
```

先按第 6.2 节在另一个终端启动本机算法服务并保持运行，再在浏览器打开终端显示的本地地址。

构建项目：

```powershell
npm run build
```

运行测试：

```powershell
npm test
```

### 6.2 算法服务运行

算法服务支持 Python 3.10–3.13 和项目依赖。云端使用 Python 3.10；2026 年 12 月 25 日本机验收使用 Python 3.12.14，详见 [验收记录](docs/A076_RUN_VERIFICATION.md)。主项目不使用神经网络模型，无需 `.pt` 权重文件。

进入算法目录：

```powershell
cd algorithms\a076_audio_watermark
```

安装依赖：

```powershell
py -m pip install -r requirements.txt
```

启动本地算法服务：

```powershell
py server.py
```

健康检查地址：

`http://127.0.0.1:8000/health`

注意：`npm run dev` 连接配置中的云端 API；老师在本机验收请运行 `npm run dev:local`，使前端连接上述本机算法服务。完整双终端步骤及 Linux 命令见 [本机验收说明](docs/A076_LOCAL_RUN.md)。

### 6.3 从新下载的仓库复跑

在项目根目录进入算法目录：

```powershell
cd algorithms\a076_audio_watermark
```

安装依赖后，运行：

```powershell
py prepare_demo.py
py verify.py
```

`prepare_demo.py` 根据仓库中的公开音频样例和方法配置准备演示所需的文件及配套密钥。已有文件会保留。

`verify.py` 也会自动执行必要的演示材料准备，并进行算法及接口验证。验证成功后显示：

`All checks passed`

验证过程可能需要几分钟

### 6.4 云端服务管理

云端服务通过 systemd 服务 `a076` 运行，项目目录为 `/root/a076`。

检查服务状态：

```bash
systemctl status a076
```

更新代码或配置后重启服务：

```bash
systemctl restart a076
```

查看最近的运行日志：

```bash
journalctl -u a076 -n 50
```

以上命令用于管理华为云服务器上的算法服务。

## 7. 项目文件说明

```text
public/
├── methods/
│   ├── index.json
│   └── a076_audio_watermark.json
└── samples/
    └── a076_audio_watermark/
        ├── original.wav
        ├── marked.wav
        └── watermark.txt

algorithms/
└── a076_audio_watermark/
    ├── crop_extract.py
    ├── watermark.py
    ├── server.py
    ├── prepare_demo.py
    ├── verify.py
    ├── Dockerfile
    ├── requirements.txt
    ├── README.md
    ├── verification.json
    ├── crop_samples/
    │   ├── README.md
    │   ├── make_crops.py
    │   ├── T01_uncut.wav
    │   ├── T02_remove_start_10s.wav
    │   ├── T03_remove_end_10s.wav
    │   ├── T04_middle_10s.wav
    │   ├── T05_beginning_10s.wav
    │   └── T06_ending_10s.wav
    ├── robustness_tests/
    ├── results/
    │   ├── experiment_report.md
    │   ├── experiment_results.csv
    │   └── T01–T06 实验结果文件
    └── website_tests/
        ├── T01_uncut.json
        ├── T02_remove_start_10s.json
        ├── T03_remove_end_10s.json
        ├── T04_middle_10s.json
        ├── T05_beginning_10s.json
        ├── T06_ending_10s.json
        ├── website_test_report.md
        └── website_test_results.csv

results/
└── integration_test_2026-12-06/
    ├── 01_method_list.png
    ├── 02_a076_detail.png
    ├── 03_embed_success.png
    ├── 04_extract_success.png
    ├── extract_report.json
    └── recovered.txt
```

其中：

- `public/`：课程平台使用的方法配置和公开演示样例。
- `algorithms/a076_audio_watermark/`：A076 算法实现、接口服务和部署相关文件。
- `algorithms/a076_audio_watermark/results/`：算法侧实验记录及结果文件。
- `algorithms/a076_audio_watermark/website_tests/`：2026 年 12 月 13 日完成的六种音频裁剪测试结果。
- `results/integration_test_2026-12-06/`：2026 年 12 月 6 日完成的早期网站集成测试截图和结果文件。
- `algorithms/a076_audio_watermark/crop_samples/`：T01–T06 六组裁剪测试音频及生成脚本 make_crops.py。
- `algorithms/a076_audio_watermark/robustness_tests/`：音频压缩、格式转换等拓展鲁棒性实验代码与相关记录。该部分属于独立的拓展尝试，不影响主项目的运行。

另有独立归档的 [拓展尝试](algorithms/a076_audio_watermark/robustness_tests/README.md) 与 [历史结果及限制](algorithms/a076_audio_watermark/robustness_tests/docs/EXPERIMENT_SUMMARY.md)，未达到通用抗压缩的目标。其完整复跑需要额外私有素材，主项目运行不依赖这些素材或拓展依赖。

## 8. 总结

本项目完成了 A076 音频水印算法的部分复现，实现了音频水印嵌入、音频裁剪定位及水印恢复等功能。

项目已接入课程算法研究平台，实现了前端页面、云端 API、音频上传、处理结果下载及手机端访问等功能。

通过六种音频裁剪情况的测试，当前实现均成功恢复了完整的 4096 位水印，与原始参考水印比较后，错误比特数均为 0，BER 均为 0.0。

目前实验主要集中在合成音频和无额外干扰的裁剪场景。真实音频、噪声干扰、音频压缩、重采样及播放速度变化等情况仍需进一步测试。
