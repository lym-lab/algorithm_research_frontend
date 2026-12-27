# 语音匿名化与跨模态水印

仓库收录两项语音处理实验。语音匿名化改变说话人的音色和节奏，同时尽量保留语句内容。跨模态水印把语音信息写入视频画面，在音轨被替换后从画面重建原声，定位发生变化的片段。

| 成员 | 学号 | 项目 | 分工 |
|---|---|---|---|
| 李昊芃 · [@a094f4d3](https://github.com/a094f4d3) | 1120240794 | N019 | 复现说话人匿名化模型，评测两条基线与八组配置，设计并验证多句筛选算法。 |
| 何宇轩 · [@tangtang-tar](https://github.com/tangtang-tar) | 1120240785 | T005 | 复现跨模态水印模型，实现原声恢复与篡改定位，完成掩码消融与跨域实验。 |

## 目录

- [项目概览](#项目概览) · [华为云在线演示](#华为云在线演示) · [本地运行](#本地运行)
- [N019 语音匿名化](#联合音色与非音色特征的语音匿名化) · [八组样例](#方法与样例) · [改进模型](#改进模型与多句联合筛选)
- [T005 跨模态水印](#跨模态水印) · [嵌入与恢复](#嵌入与恢复样例) · [篡改定位](#篡改定位)
- [项目结构](#目录结构) · [运行环境](#运行环境) · [模型下载](#模型下载)
- [安装与运行](#安装与运行) · [HTTP 接口](#http-接口)
- [数据集与划分](#数据集与划分) · [训练与评测](#训练与评测) · [测试](#测试) · [常见问题](#常见问题)

***

## 项目概览

| 方法 | 课程平台 ID | 输入与输出 | 文档 |
|---|---|---|---|
| 语音匿名化 | [`n019`](public/methods/n019.json) | WAV、FLAC → 匿名语音、处理报告 | [八组样例](#方法与样例) · [训练与评测](algorithms/n019/README.md) |
| 跨模态水印嵌入 | [`t005_embed`](public/methods/t005_embed.json) | 带音轨的 MP4 → 带水印的 MP4 | [嵌入与恢复](algorithms/t005/README.md) |
| 语音恢复与篡改定位 | [`t005_recover`](public/methods/t005_recover.json) | 带水印的 MP4 → WAV、时间轴、区间报告 | [训练与掩码消融](algorithms/t005/training/README.md) · [实验说明页](public/t005.html) |

### 华为云在线演示

两个项目的前端、推理服务和模型均已部署在[华为云服务器](http://139.9.39.125/)上。三个方法共用一个入口，支持样例试听、文件上传、参数设置、在线处理、结果预览与下载。

[语音匿名化](http://139.9.39.125/#/methods/n019) · [水印嵌入](http://139.9.39.125/#/methods/t005_embed) · [恢复与定位](http://139.9.39.125/#/methods/t005_recover)

语音匿名化可切换八种时长与声码器组合。跨模态水印可将语音嵌入视频画面，再从带水印的视频恢复原声，查看音轨被替换的时间区间。两个工作台可从页首相互切换。

在线服务使用 CPU，一次处理一个请求。多句联合筛选、模型训练和批量评测通过仓库中的脚本单独运行。

### 本地运行

[模型下载与校验](#模型下载) · [安装与运行](#安装与运行) · [数据集与划分](#数据集与划分) · [训练与评测](#训练与评测)

在仓库根目录执行 `npm install --no-package-lock` 和 `npm run dev`，打开[方法集合](http://127.0.0.1:5173/#/catalog)。三个方法共用前端，静态样例无需模型。处理自己的文件时，语音匿名化使用 [8178 端口](#安装与运行)，跨模态水印使用 [8765 端口](algorithms/t005/README.md#本地服务)。

***

## 联合音色与非音色特征的语音匿名化

本项目复现 Bakari 等人在 [Joint Timbral and Non-Timbral Speaker Anonymisation](https://www.isca-archive.org/odyssey_2026/bakari26_odyssey.pdf)（Odyssey 2026）中提出的离散单元语音匿名化方法。系统从输入语音中提取离散单元，保留或重新预测每个单元的时长，再根据目标说话人的特征合成语音。

代码包括论文中的八种时长与声码器组合、模型训练、批量推理和说话人验证评测。我们在条件时长模型上增加了按句长筛选目标说话人的选项，默认关闭。

[语音样例](#方法与样例) · [目录结构](#目录结构) · [运行环境](#运行环境) · [数据集](#数据集与划分) · [安装与运行](#安装与运行) · [接口](#http-接口) · [训练与评测](#训练与评测) · [在线演示](http://139.9.39.125/)

### 方法与样例

[原始录音](public/samples/n019/input.wav)长 14.84 秒。表中八段录音都使用种子 42 和目标说话人 8536。点击场景名可打开对应的 WAV 文件。

`DU-X-Y` 中，DU 表示离散单元，X 表示时长的来源，Y 表示声码器使用的说话人特征。NT 是侧重非音色信息的 250 维说话人向量，ECAPA 是由 ECAPA-TDNN 提取的 192 维说话人向量。

| 时长来源 | NT 声码器 | ECAPA 声码器 |
|---|---|---|
| 原始录音 | [DU-orig-nt](public/samples/n019/DU-orig-nt-42.wav) | [DU-orig-ecapa](public/samples/n019/DU-orig-ecapa-42.wav) |
| 仅根据单元序列预测 | [DU-pred-nt](public/samples/n019/DU-pred-nt-42.wav) | [DU-pred-ecapa](public/samples/n019/DU-pred-ecapa-42.wav) |
| 单元序列与目标 NT 向量 | [DU-nt-nt](public/samples/n019/DU-nt-nt-42.wav) | [DU-nt-ecapa](public/samples/n019/DU-nt-ecapa-42.wav) |
| 单元序列与目标 ECAPA 向量 | [DU-ecapa-nt](public/samples/n019/DU-ecapa-nt-42.wav) | [DU-ecapa-ecapa](public/samples/n019/DU-ecapa-ecapa-42.wav) |

样例选自 Garth Comira 朗读的 *Ashiel Mystery – A Detective Story* 第 2 章（[原音频](https://librosa.org/data/audio/5703-47212-0000.ogg) · [署名](https://librosa.org/data/audio/5703-47212-0000.txt) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。录音经重采样、单声道转换和匿名化处理。

[单元提取](algorithms/n019/src/n019/units.py)使用 HuBERT 第 6 层特征和 200 类 K-means 码本，每帧对应 20 毫秒。连续重复的单元合并后，序列 `[7, 7, 7, 2, 2, 9]` 可以写成单元 `[7, 2, 9]` 和时长 `[3, 2, 1]`。`orig` 保留这组时长，其余三种配置由[时长预测器](algorithms/n019/src/n019/duration.py)重新估计。合成时，按帧数展开单元序列，再与说话人向量一起送入 [Unit HiFi-GAN](algorithms/n019/src/n019/hifigan.py)。

### 句长筛选

目标说话人会影响条件时长模型的预测。以 `DU-ecapa-nt` 为例，无条件模型预测这句话长 720 帧（14.40 秒）。条件模型对四个候选人的预测分别为 773、744、718 和 730 帧。程序取与 720 帧相差最小的一项，再用同一个人的 NT 向量合成语音。

| 候选数 | 选中的说话人 | 预测帧数 | 与参考句长的绝对差 | 合成录音 |
|---:|---:|---:|---:|---|
| 1 | 8536 | 773 | 1.06 秒 | [15.46 秒](public/samples/n019/DU-ecapa-nt-42.wav) |
| 2 | 1495 | 744 | 0.48 秒 | [14.88 秒](public/samples/n019/DU-ecapa-nt-42-k2.wav) |
| 4 | 3196 | 718 | 0.04 秒 | [14.36 秒](public/samples/n019/DU-ecapa-nt-42-k4.wav) |

筛选只比较整句时长，不约束各个词的停顿位置。表中参考值来自 `pred`，与原始录音的时长不同。说话人身份泄露程度另用声纹验证实验评估。

### 改进模型与多句联合筛选

同一人连续发布多段匿名语音时，听感不同的录音仍可能保留相似的说话习惯。把多句声纹取平均后，随机换声产生的差异会减弱，原说话人反而更容易被识别。

我们在 NT 和 ECAPA 两种声码器上加入了[多句联合筛选](algorithms/n019/README.md#多句联合筛选)。每句生成六条候选，分别改变目标音色、局部语速或输入采样节奏。E-VPC 和 W-NT 同时评估当前句与历史发言的声纹。筛选器优先选择累计风险低的候选，再比较单句风险。只有最终发布的那一条会进入下一句的历史记录。

报告第 5 章使用 LS360 中 192 名说话人的录音。每人连续发布十句后，用 W-NT 从原声库中检索说话人。首位命中率越低，身份越难识别。

| 声码器 | 筛选前 | 联合筛选后 |
|---|---:|---:|
| NT | 31.73% | 3.42% |
| ECAPA | 25.11% | 3.09% |

[候选生成](algorithms/n019/src/n019/joint_release.py) · [筛选与历史更新](algorithms/n019/src/n019/joint_selector.py) · [复测录音与顺序](algorithms/n019/README.md#多句实验划分)

两组的语音质量均有小幅下降。多句模式在命令行中按说话人分别运行。网页每次处理一条录音，请求之间不共享声纹历史。

***

## 跨模态水印

本项目复现 Kim 等人在 [Interspeech 2025](https://www.isca-archive.org/interspeech_2025/kim25e_interspeech.html) 发表的 *Cross-Modal Watermarking for Authentic Audio Recovery and Tamper Localization in Synthesized Audiovisual Forgeries*，网络结构参考[作者实现](https://github.com/EuroMinyoung186/CMW_SAVF)。

模型将每 40 毫秒语音与一帧画面对齐。恢复时，生成器只读取画面，再将恢复语音与当前音轨按 10 毫秒窗口比较。普通视频没有这份水印，无法用此方法还原已丢失的语音。

### 嵌入与恢复样例

| 五秒样例 | 文件 | 说明 |
|---|---|---|
| 嵌入 | [原始视频](public/samples/t005_embed/source.mp4) · [带水印视频](public/samples/t005_embed/protected.mp4) | 使用面部掩码模型，网页编码为 `web` |
| 替换 | [替换后的视频](public/samples/t005_recover/changed.mp4) | 保留画面，将 1.50–3.00 秒的语音换成另一句话 |
| 恢复 | [重建语音](public/samples/t005_recover/recovered.wav) · [定位报告](public/samples/t005_recover/intervals.json) | 阈值 0.508，检出 1.18 秒，漏检 0.32 秒，区间外误报 0 秒 |

### 篡改定位

[对比试听](http://139.9.39.125/#/methods/t005_recover)将原声、视频当前音轨和恢复语音对齐到同一时间轴。点击波形可以定位，切换音轨保留进度。“只听替换段”与“依次播放”可同时使用。

| 样例 | 实际替换 | 检出时长 | 定位结果 |
|---|---|---|---|
| [同音色替换](public/samples/t005_recover/changed.mp4) | 1.50–3.00 秒 | 1.18 秒 | [IoU 78.67%](public/samples/t005_recover/intervals.json) |
| [跨音色替换](public/samples/cmw/cross.mp4) | 0.75–2.75 秒 | 1.73 秒 | [IoU 86.50%](public/samples/cmw/cross.json) |
| [未替换对照](public/samples/cmw/clean.mp4) | 无 | 0 秒 | [0 / 500 个窗口误报](public/samples/cmw/clean.json) |

跨音色样例用 [DU-orig-nt 的匿名朗读](public/samples/n019/DU-orig-nt-42.wav)中 0.40–2.40 秒的片段替换原音轨的一部分，画面保留水印。未替换对照由嵌入结果直接恢复。三个例子只展示单条视频的处理效果。[方法介绍](http://139.9.39.125/#/methods/t005_recover/paper)中的四张表来自原项目实验记录，仓库未包含 HDTF 原始视频与逐条评分档案。

在[处理视频](http://139.9.39.125/#/methods/t005_embed/process)中选择“载入原始样例”，点击“嵌入水印”。生成视频后，点击“用这个视频恢复语音”，再选择“恢复并定位”。若要复查替换样例，先在试听页选择对应样例，再到“恢复与定位”载入该视频。两个项目可通过页首的切换按钮互访。

[单文件说明页](public/t005.html)下载后可离线打开，包含同音色示例和四张表。通过站点访问旧地址时自动进入新版试听页。

### 命令行样例

```bash
cd algorithms/t005
python watermark.py embed ../../public/samples/t005_embed/source.mp4 marked --codec web
python watermark.py recover ../../public/samples/t005_recover/changed.mp4 restored
```

运行以上命令需要[安装依赖并放置权重](algorithms/t005/README.md#环境与权重)。将第二条 Python 命令的输入改为 `marked/protected.mp4` 可检查未替换音轨的对照结果。

***

## 项目结构与运行环境

### 目录结构

```text
.
├── package.json                      前端依赖与运行命令
├── src/
│   ├── main.jsx                      页面路由和方法注册
│   ├── pages/
│   │   ├── Studio.jsx                场景、种子与候选数
│   │   ├── Recording.jsx             文件提交、结果预览与下载
│   │   ├── MethodGuide.jsx           语音匿名化方法介绍
│   │   ├── Watermark.jsx             水印样例、三轨试听与时间轴
│   │   ├── WatermarkLab.jsx          视频嵌入、恢复与结果下载
│   │   └── WatermarkGuide.jsx        跨模态水印原理与实验表
│   └── components/VoiceCompare.jsx   原声与匿名录音的同步播放
├── public/
│   ├── methods/                      课程平台方法配置
│   ├── samples/n019/                 原声、32 段合成语音及生成记录
│   ├── samples/t005_embed/           原视频与水印视频
│   ├── samples/t005_recover/         同音色替换视频、恢复语音和定位结果
│   └── samples/cmw/                  试听音轨、跨音色替换与未替换对照
├── tests/                            前端与样例测试
├── algorithms/n019/
│   ├── README.md                     数据准备、训练与评测命令
│   ├── start.sh                      本地推理服务
│   ├── check_offline.py              课程样例与接口校验
│   ├── service/n019_service/
│   │   ├── app.py                    HTTP 接口与任务文件管理
│   │   ├── backend.py                特征提取、目标选择与语音合成
│   │   └── config.py                 服务配置
│   ├── src/n019/
│   │   ├── units.py                  HuBERT 特征提取与量化
│   │   ├── extract_speakers.py       NT、ECAPA 向量提取
│   │   ├── duration.py               单元时长预测
│   │   ├── hifigan.py                生成器与判别器
│   │   ├── vocoder.py                声码器训练与权重加载
│   │   ├── prepare_data.py          训练语料清单
│   │   ├── split_manifest.py        按说话人划分训练集和开发集
│   │   ├── prepare_vpc_manifest.py  合并官方测试分区
│   │   ├── prepare_test_index.py    构建音质评测索引
│   │   ├── prepare_train360.py      核对 LS360 语句编号
│   │   ├── joint_release.py          六候选合成与按序发布
│   │   ├── joint_selector.py         多句历史评分与选择
│   │   ├── anonymize.py              批量匿名化
│   │   └── assemble_paper_metrics.py 指标汇总
│   ├── scripts/
│   │   ├── prepare_libri_test.py     按 VPC 清单整理测试音频
│   │   ├── train.sh                  时长模型和声码器训练
│   │   ├── model_manifest.py         自训模型与码本校验
│   │   ├── batch.sh                  批量推理和 VPC 格式导出
│   │   ├── prepare_asr.sh            本地 ASR 配置
│   │   ├── install_fairseq.sh        UTMOS 依赖安装
│   │   └── evaluate.sh               九项评测与汇总
│   ├── configs/                      攻击器配置、论文表 1 和多句实验划分
│   └── tests/                        算法与波形测试
├── algorithms/t005/                 跨模态水印、训练与本地接口
│   ├── training/prepare_hdtf.py      训练片段、PCM 与测试编号检查
│   └── training/train.py             三种掩码的模型训练
└── docs/                             课程平台文档
```

单文件请求由 [app.py](algorithms/n019/service/n019_service/app.py) 接收，调用 [backend.py](algorithms/n019/service/n019_service/backend.py) 中的 `N019Backend.process`。批量推理从 [anonymize.py](algorithms/n019/src/n019/anonymize.py) 读取预先提取的单元和目标映射，不依赖网页或 HTTP 服务。

### 运行环境

| 组件 | 环境 | 依赖文件 |
|---|---|---|
| 试听页面 | Node.js 24.14、npm 11.9，React 19、Vite 6 | [package.json](package.json)、[pnpm-lock.yaml](pnpm-lock.yaml) |
| 语音匿名化推理 | Python 3.11、PyTorch 与 torchaudio 2.5.1、FastAPI、Uvicorn。CPU 可运行 | [service/requirements.txt](algorithms/n019/service/requirements.txt) |
| 匿名化模型训练 | Linux、Bash 4 以上、Python 3.11，支持 BF16 的 GPU。示例使用 CUDA 12.4 版 PyTorch | [requirements-train.txt](algorithms/n019/requirements-train.txt) |
| 匿名化九项评测 | 训练环境、VoicePrivacy 2024 v2、W-PRO、UTMOS22、WhiSQA 及相应权重 | [评测环境与文件位置](algorithms/n019/README.md#九项评测) |
| 水印嵌入与恢复 | Python 3.11、PyTorch、FFmpeg 和 FFprobe。CPU 可运行 | [水印环境与权重](algorithms/t005/README.md#环境与权重) |

前端与推理服务分别启动。仓库内的音频样例可以直接播放。处理新录音需要另行取得配套模型。训练与正式评测还需要原始语料和第三方工具，均未打入源码包。CPU 推理与 GPU 训练使用独立的 Python 虚拟环境。

### 模型下载

[百度网盘下载模型权重](https://pan.baidu.com/s/1xS0teUuIHLB9Dfuib4_XOg?pwd=jixq) · 提取码 `jixq`

语音模型包中的 [HuBERT Base LS960](https://huggingface.co/facebook/hubert-base-ls960) 采用 [Apache License 2.0](docs/licenses/HuBERT-Apache-2.0.txt)。该许可仅指 HuBERT 组件。

| 文件 | 内容 |
|---|---|
| `N019_models.zip` · 330.4 MiB | HuBERT、码本、三个时长预测器、两个声码器及目标向量库 |
| `T005_models.zip` · 163.6 MiB | 面部掩码推理权重及三组训练快照 |

只运行一个项目时，下载对应的 ZIP 即可。将文件放在仓库根目录，与 [SHA256SUMS](SHA256SUMS) 和 `package.json` 同级。解压后，语音匿名化模型位于 `models/base/` 和 `models/du/`，水印模型位于 `models/t005/`。

在 Linux 或 WSL 中按需执行对应的一行。校验通过后才会解压，已有文件会保留。

```bash
grep '  N019_models[.]zip$' SHA256SUMS | sha256sum -c - && unzip -n N019_models.zip
grep '  T005_models[.]zip$' SHA256SUMS | sha256sum -c - && unzip -n T005_models.zip
```

在 Windows PowerShell 中可用 `Get-FileHash .\*_models.zip -Algorithm SHA256` 核对上方清单，再将 ZIP 解压到仓库根目录。

[多句联合筛选](algorithms/n019/README.md#多句联合筛选)还需要 W-PRO 和 VPC 原声 ASV。外部声纹模型、评测工具和语料需分别获取，见[训练与评测手册](algorithms/n019/README.md)。

***

## 安装与运行

### 前端

前端基于[课程平台](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7)开发。[本地运行手册](docs/local.md)包含 Linux、WSL 和 Windows PowerShell 命令。

在仓库根目录执行。开发服务器默认地址为 [http://127.0.0.1:5173](http://127.0.0.1:5173/#/methods/n019)，实际端口以 Vite 输出为准。

```bash
npm install --no-package-lock
npm run dev
```

“试听”和“方法介绍”使用仓库内的音频与元数据。“处理录音”需要启动推理服务。本地开发时，页面默认连接 `http://127.0.0.1:8178`。其他地址可通过 `VITE_DU_API` 指定，例如 `VITE_DU_API=http://localhost:8178 npm run dev`。

### 语音匿名化服务

#### 推理模型

[模型包](#模型下载)与源码分开发放。没有配套模型时，可直接试听静态样例，或按[训练与导出](algorithms/n019/README.md#训练与导出)生成自己的模型。配套的 `models/` 与根目录的 `package.json` 同级。推理使用 CPU，无需训练语料。文件校验值见[模型清单](algorithms/n019/service/n019_service/du_hashes.json)和[样例记录](public/samples/n019/studio.json)。

```text
models/
├── base/
│   ├── hubert/
│   │   ├── config.json
│   │   ├── preprocessor_config.json
│   │   └── pytorch_model.bin
│   └── kmeans_k200.npz
└── du/
    ├── pred_duration.pt
    ├── nt_duration.pt
    ├── ecapa_duration.pt
    ├── nt_vocoder.pt
    ├── ecapa_vocoder.pt
    ├── nt_target_bank.npz
    └── ecapa_target_bank.npz
```

#### 本地服务（Linux 或 WSL）

在仓库根目录另开终端。以下命令适用于 Linux 或 WSL，使用 Python 3.11 和 CPU 版 PyTorch。

```bash
MODEL_ROOT="$PWD/models"
cd algorithms/n019
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r service/requirements.txt -e .
export N019_ASSETS="$MODEL_ROOT/base"
export N019_DU_ASSETS="$MODEL_ROOT/du"
bash start.sh
```

#### Windows PowerShell

```powershell
$models = (Resolve-Path .\models).Path
Set-Location .\algorithms\n019
py -3.11 -m venv .venv
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r service/requirements.txt -e .
$env:PYTHONPATH = "$PWD\src;$PWD\service"
$env:N019_HUBERT_MODEL = "$models\base\hubert"
$env:N019_CODEBOOK = "$models\base\kmeans_k200.npz"
$env:N019_DU_ASSETS = "$models\du"
$env:N019_DEVICE = "cpu"
$env:N019_BIND_HOST = "127.0.0.1"
$env:N019_BIND_PORT = "8178"
$env:N019_PUBLIC_BASE_URL = "http://127.0.0.1:8178"
$env:N019_RESULTS_DIR = "$HOME\.local\share\n019\results"
& $python -m n019_service
```

服务启动后，[健康检查](http://127.0.0.1:8178/health)返回 `ready: true`，`model.scenarios` 列出八个场景。“处理录音”页支持上传 WAV、FLAC，也可以直接使用示例录音。处理结果包括匿名语音和 JSON 报告。

### 跨模态水印服务

[环境与权重](algorithms/t005/README.md#环境与权重) · [本地服务](algorithms/t005/README.md#本地服务)

***

## HTTP 接口

| 服务 | 本地请求地址 | 输入限制 | 操作说明 |
|---|---|---|---|
| 语音匿名化 | `POST http://127.0.0.1:8178/process` | WAV 或 FLAC，1–30 秒，最大 20 MiB | [启动服务](docs/local.md#语音匿名化服务) · [请求与结果下载](docs/local.md#http-接口) |
| 水印嵌入与恢复 | `POST http://127.0.0.1:8765/api/process` | 带音轨的 MP4，0.4–12 秒，最大 24 MiB | [启动服务](algorithms/t005/README.md#本地服务) · [处理视频](algorithms/t005/README.md#处理视频) |

### 语音匿名化请求

`POST /process` 接收 `multipart/form-data`。`input_file` 为单个音频文件，时长 1 至 30 秒，最大 20 MiB。`method_id` 固定为 `n019`。`parameters` 为 JSON 字符串，传入 `{}` 使用默认值。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `scenario` | `DU-orig-nt` | [方法与样例](#方法与样例)中的八种组合之一 |
| `seed` | `42` | 0 至 2147483647 的整数。与输入文件摘要及固定的抽样标识共同决定候选顺序，切换场景不会改变候选人 |
| `candidates` | `1` | 可取 1、2、4。只有 `DU-nt-*` 和 `DU-ecapa-*` 支持多候选 |

以下请求使用[原始录音](public/samples/n019/input.wav)和四候选配置。在仓库根目录执行。

```bash
mkdir -p demo
curl -fsS http://127.0.0.1:8178/process \
  -F 'input_file=@public/samples/n019/input.wav;type=audio/wav' \
  -F 'method_id=n019' \
  -F 'parameters={"scenario":"DU-ecapa-nt","seed":42,"candidates":4}' \
  -o demo/response.json
```

响应中的 `artifacts` 列出 `anonymized.wav` 和 `report.json` 的下载地址。前者是 16 kHz 单声道语音，后者记录所选目标、输入输出时长、模型指纹和候选帧数。本例的 `target_speaker` 为 `3196`，`selection.selected_index` 为 `2`，输出时长为 14.36 秒。

### 下载结果并校验音频

```bash
python3 - <<'PY'
import hashlib, json, urllib.request
from pathlib import Path

out = Path("demo")
response = json.loads((out / "response.json").read_text(encoding="utf-8"))
for item in response["artifacts"]:
    name = {"audio": "anonymized.wav", "json": "report.json"}[item["kind"]]
    with urllib.request.urlopen(item["url"], timeout=30) as stream:
        (out / name).write_bytes(stream.read())
report = json.loads((out / "report.json").read_text(encoding="utf-8"))
assert hashlib.sha256((out / "anonymized.wav").read_bytes()).hexdigest() == report["output"]["sha256"]
print(report["target_speaker"], report["output"]["duration_seconds"], report["selection"])
PY
```

本地服务串行处理请求。输入在处理后删除，结果默认存放在 `~/.local/share/n019/results/<任务ID>/`，保留 24 小时后按小时清理。浏览器取消等待时，服务端可能仍在处理。下载到 `demo/` 的副本由本地用户管理。

[课程平台配置](public/methods/n019.json)中的 `adapter.endpoint` 指向公网服务 `http://139.9.39.125/process`。工作台可通过 `VITE_DU_API` 连接其他实例，并从健康接口读取服务实际使用的方法 ID。[公网健康接口](http://139.9.39.125/health)返回八个可用场景。公网服务使用 HTTP，仅适合已获授权的非敏感录音。处理后的语音仍可能保留口音和节奏等身份线索。

***

## 数据集与划分

网页样例随源码提供。处理自己的音视频只需相应的[模型包](#模型下载)和推理环境。训练、批量合成和复现实验还要准备下列数据。

### 语音匿名化数据

LibriSpeech 和 LibriTTS 的 `train-clean-100.tar.gz` 同名。下载时分别存到 `downloads/LibriSpeech/` 和 `downloads/LibriTTS/`，解压后保留说话人和章节目录。

| 数据集 | 分区 | 用途 |
|---|---|---|
| [LibriSpeech](https://www.openslr.org/12/) | `train-clean-100` | 从连续相同的离散单元统计时长，训练时长预测器 |
| [LibriTTS](https://www.openslr.org/60/) | `train-clean-100` | 用单元、说话人特征和原始波形训练声码器 |
| [LibriTTS](https://www.openslr.org/60/) | `train-other-500` | 提取同一组候选说话人的 NT 与 ECAPA 向量 |
| [LibriSpeech](https://www.openslr.org/12/) | `train-clean-360`（LS360） | 对 921 名说话人的 104,014 条录音做匿名化，训练 S 攻击器 |
| [LibriSpeech](https://www.openslr.org/12/) | `test-clean` 中的 [VoicePrivacy 2024 评测子集](https://www.voiceprivacychallenge.org/docs/VoicePrivacy_2024_Eval_Plan_v2.1.pdf#page=5)（`libri_test`） | 评测说话人验证、语音识别和音质 |

`libri_test` 需要把录音和清单配在一起。本实验从 [LibriSpeech test-clean](https://www.openslr.org/resources/12/test-clean.tar.gz) 解出 FLAC，按 [VoicePrivacy 2024 的 data.zip](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/releases/tag/data.zip) 中三份 `wav.scp` 选出 1,934 条，转成 16 kHz 单声道 WAV。清单包自带参考文本和验证配对，不含音频。[整理脚本](algorithms/n019/scripts/prepare_libri_test.py)也支持已有的原始 WAV，见[下载与整理命令](algorithms/n019/README.md#测试数据)。

这批录音来自 40 名说话人。29 人的 438 条录音用于注册，另外 1,496 条用于试验和 WER 计算（女性 734 条、男性 762 条）。UTMOS 和 WhiSQA 覆盖全部 1,934 条。完整九项评测还要用同一场景匿名化 LS360，再训练两套 S 攻击器。

多句联合筛选另用 LS360 的 192 名说话人。仓库附有[语句编号与顺序](algorithms/n019/configs/joint_split.csv)和[按说话人取音频的示例](algorithms/n019/README.md#多句实验划分)。每人连续发布的 10 句共 1,920 条，单独统计。

训练时，本项目按说话人划分声码器开发集。[split_manifest.py](algorithms/n019/src/n019/split_manifest.py) 使用固定种子 `20261102` 随机留出约 5% 的说话人，同一人的录音只出现在训练集或开发集中的一侧。时长模型的默认训练命令使用全部 train-clean-100 训练样本，不另划开发集。

[训练数据构建](algorithms/n019/README.md#训练数据)包括语料解包、清单生成、单元提取和开发集划分。[测试数据构建](algorithms/n019/README.md#测试数据)包括 VPC 目录、LS360 对齐、目标映射和完整性检查。

### 跨模态水印数据

[HDTF](https://github.com/MRzzm/HDTF) 提供原视频链接、讲话时间段和人脸裁剪参数。训练前需按这些信息整理片段，再提取同名 PCM 音轨。训练脚本按原视频编号检查 98 个训练视频与 312 个测试视频之间是否有重叠。

[数据整理与索引生成](algorithms/t005/training/README.md#整理-hdtf)说明了视频切分、文件命名、采样格式和两份 JSON 索引。原实验材料未提供具体的 98/312 编号清单和四张表的逐条评测脚本。自行划分可以重新训练，无法据此核实与原表使用了相同的片段。

***

## 训练与评测

下列语音匿名化命令在 `algorithms/n019/` 下执行，环境与数据准备见 [N019 手册](algorithms/n019/README.md)。水印模型的三组掩码训练见 [T005 训练配置](algorithms/t005/training/README.md)。

### 语音匿名化模型训练

以下命令依赖[训练数据](algorithms/n019/README.md#训练数据)一节生成的单元清单和说话人向量。时长模型使用 LibriSpeech train-clean-100，声码器使用 LibriTTS train-clean-100。目标说话人来自 LibriTTS train-other-500。原始时长直接从输入中提取，八种组合共用三个时长模型和两个声码器。

```bash
source .train/bin/activate
source scripts/env.sh
for mode in pred nt ecapa; do bash scripts/train.sh duration "$mode" || break; done
for voice in nt ecapa; do bash scripts/train.sh vocoder "$voice" || break; done
```

训练脚本将推理权重写入 `runs/du/`。配套的演示权重来自已有实验，重新训练的模型和评测结果单独保存。

### 批量推理与评测

运行前需完成[测试数据构建](algorithms/n019/README.md#测试数据)和[评测环境配置](algorithms/n019/README.md#九项评测)。以下命令使用配套模型。使用自训模型时，将 `N019_DU_ASSETS` 设为 `"$PWD/runs/du"`，并用训练时的码本提取两个分区的单元。

示例场景为 `DU-ecapa-nt`，批次名为 `run01`。两个分区和评测脚本使用相同的场景、批次和模型。批处理按固定映射生成音频，网页的候选数设置不会影响该流程。

```bash
source scripts/env.sh
export N019_DU_ASSETS="$PWD/../../models/du"
bash scripts/batch.sh DU-ecapa-nt run01 libri_test
bash scripts/batch.sh DU-ecapa-nt run01 train-clean-360
bash scripts/evaluate.sh DU-ecapa-nt run01
cat runs/DU-ecapa-nt/run01/nine.json
cat runs/DU-ecapa-nt/run01/comparison.md
```

WER 在 1,496 条试验语音上计算，UTMOS 和 WhiSQA 在 1,934 条测试语音上计算。E-VPC 和 W-NT 分别报告三种条件下的等错误率（EER）。I 使用原声注册，L 使用匿名语音注册，S 还要在同一系统生成的 104,014 条匿名训练语音上重新训练攻击器。本项目两种 S 攻击器各训练 10 轮。

自训权重对应的路径为 `$PWD/runs/du`。更换权重或目标映射时同时更换批次名。

九项结果写入 `runs/DU-ecapa-nt/run01/nine.json`，与论文表 1 的差值见同目录的 `comparison.md`。[句长筛选实验](algorithms/n019/README.md#句长筛选实验)单独统计候选数对预测时长的影响。

### 水印模型训练与掩码消融

[训练手册](algorithms/t005/training/README.md)列出无掩码、随机掩码和人脸掩码三组实验的配置。权重校验、导出和样例验证见[训练与验证](algorithms/t005/README.md#训练与验证)。

***

## 验证与排查

### 测试

前端在仓库根目录执行 `npm test` 和 `npm run build`。Python 测试分别见[语音匿名化测试](algorithms/n019/README.md#测试)和[跨模态水印训练与验证](algorithms/t005/README.md#训练与验证)。

前端验证使用 Windows 和 Node.js 24.14。语音匿名化的基础测试使用 Python 3.11，八场景批量合成和 32 条接口样例检查另需配套模型。Ryzen 9 7940HX 上，服务就绪后处理上述 14.84 秒样例的一次请求耗时约 2.1 秒。五个模型均做过小样本训练和重新加载测试，未在此次打包时重跑全量训练与评测。

### 常见问题

| 现象 | 检查项 |
|---|---|
| 试听正常，处理录音显示服务未连接 | 访问 [本机健康接口](http://127.0.0.1:8178/health)，核对服务端口及前端 `VITE_DU_API`。HTTPS 页面可能拦截 HTTP 请求 |
| 提示模型哈希不匹配 | 检查权重是否放在同一版本的目录下。自训模型使用自己的 `manifest.json` |
| 接口返回 422 | 核对文件类型、时长、三个表单字段及 `candidates` 与场景的组合 |
| 测试语音不足 1,934 条 | 核对三份原始 `wav.scp`、录音路径和合并清单。官方元数据压缩包中没有 WAV |
| 没有 S 结果 | 检查 LS360 对齐、匿名化输出行数、攻击器训练是否结束，以及两个分区的实验后缀是否相同 |
