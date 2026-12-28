# 第A018+A010+A002组：面向语音安全的音频水印与声音保护技术研究及实现

**VoiceShield** 将三个开源方法接入同一课程前端：用音频水印记录来源，在合成训练之前处理录音，或在语音转换前处理音色参考。它们回答不同的问题，不能用一个“防护率”概括。

> **运行入口**：[按步骤准备环境、模型和样例](algorithms/voiceshield/SETUP.md) → [启动服务](#6-启动与运行) → [验证三组样例](#7-样例与实际结果)。本项目验证过华为云私有部署，不提供开放公网服务。仓库包含三种方法的展示样例，不含模型权重。SafeSpeech 可直接试听两组输入和输出，重新推理需安装依赖并准备权重及对齐特征。

## 1. 小组与项目

| 项目 | 内容 |
|---|---|
| 组号与选题 | 第A018+A010+A002组 · 面向语音安全的音频水印与声音保护技术研究及实现 |
| 成员 | 王彦森，GitHub：infinus7，单人组 |
| 方法 ID | `local_silentcipher`、`local_safespeech`、`local_mimic_blocker` |
| 本组 Fork 与分支 | [infinus7 的 Fork](https://github.com/infinus7/algorithm_research_frontend) · [voiceshield-submission 分支 README](https://github.com/infinus7/algorithm_research_frontend/blob/voiceshield-submission/README.md) |
| 课程权重获取 | [夸克网盘下载 VoiceShield-Models-9.zip](https://pan.quark.cn/s/c46f04257708?pwd=pQmM) · 提取码：`pQmM` · 9 项资源，约 1.62 GB。解压和校验见第 5 节。 |

## 2. 论文与代码来源

基于[教师平台 bc0f399](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7)，保留原有方法、界面与交互组件。以下算法基线按固定提交恢复；[本组适配代码](algorithms/voiceshield/scripts)与本提交分支同步。

| 方法 | 论文 | 固定基线与许可 |
|---|---|---|
| A018 | M. K. Singh 等，[SilentCipher: Deep Audio Watermarking](https://arxiv.org/abs/2406.03822)，Interspeech 2024 | [Sony / silentcipher](https://github.com/sony/silentcipher/tree/c11afe0e2df73f1ac0f848e2903b8af36e6a0b10) · [MIT](algorithms/voiceshield/licenses/SilentCipher-LICENSE) |
| A010 | Z. Zhang 等，[SafeSpeech](https://www.usenix.org/conference/usenixsecurity25/presentation/zhang-zhisheng)，USENIX Security 2025 | [SafeSpeech](https://github.com/wxzyd123/SafeSpeech/tree/3345f42e2891d116acbb8f3c5a49bb0c7534fc6e) · [主体 MIT](https://github.com/wxzyd123/SafeSpeech/blob/3345f42e2891d116acbb8f3c5a49bb0c7534fc6e/LICENSE) · [Bert-VITS2 子模块 AGPL-3.0](https://github.com/wxzyd123/SafeSpeech/blob/3345f42e2891d116acbb8f3c5a49bb0c7534fc6e/bert_vits2/LICENSE) |
| A002 | G. Y. Yu 等，[Mimic Blocker: Self-Supervised Adversarial Training for Voice Conversion Defense with Pretrained Feature Extractors](https://www.isca-archive.org/interspeech_2025/yu25c_interspeech.html)，Interspeech 2025 | [Mimic-Blocker](https://github.com/yugwangyeol/Mimic-Blocker/tree/c7b0ae79bc647ce911a50b61262d3d0906185584) · 上游 README 标 MIT，未见独立许可文件 · [官方样例页](https://2junhyeok.github.io/MimicBlocker/) |

数据来源：[LibriTTS](https://www.openslr.org/60/)（Zen 等，2019；同一说话人三句，提取对齐特征、生成处理音）与 [LibriSpeech test-clean](https://www.openslr.org/12/)（Panayotov 等，2015；抽取 200 句作模型和基线对照）均为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。先导实验另用 [FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset) 数字录音，重采样、拼接、补零和匹配电平，许可为 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。本仓库仅提供两条 LibriTTS 录音及其处理音（CC BY 4.0）。原始 WAV 取自 [SafeSpeech 收录的 5339 号说话人](https://github.com/wxzyd123/SafeSpeech/tree/3345f42e2891d116acbb8f3c5a49bb0c7534fc6e/data/LibriTTS/5339)，短句 `5339_14134_000091_000007`、长句 `5339_14133_000013_000000` 未改动；对应输出由本组分别执行一次 SafeSpeech 单步优化生成。源码许可不能替代权重、音频及部署授权。

## 3. 本组实现内容

| 方法及配置 | 实际实现 | 代码入口 |
|---|---|---|
| [A018 · SilentCipher](public/methods/local_silentcipher.json) | 接入 44.1 kHz 水印模型；支持写入、保存后重读，以及仅凭下载文件独立检测。 | [编解码](algorithms/voiceshield/scripts/decode_a018.py) · [置零对照](algorithms/voiceshield/scripts/a018_silence.py) |
| [A010 · SafeSpeech](public/methods/local_safespeech.json) | 为英文样本匹配标注和音素，校验文本特征；冻结合成模型，调用原扰动优化函数。新增样例先登记，再上传原文件。 | [登记](algorithms/voiceshield/scripts/a010_sample.py) · [文本特征](algorithms/voiceshield/scripts/a010_features.py) · [优化](algorithms/voiceshield/scripts/run_a010.py) |
| [A002 · Mimic Blocker](public/methods/local_mimic_blocker.json) | 可切换两套预训练生成器，实际推理后在课程页下载处理音频及诊断报告；旧独立实验台只返回诊断。 | [模型推理](algorithms/voiceshield/scripts/run_a002.py) · [接口](algorithms/voiceshield/scripts/course_adapter.py) |

[方法索引](public/methods/index.json)指定各方法配置。课程网页向 `POST http://127.0.0.1:7860/course/process` 同步发送 `multipart/form-data`：`method_id` 是方法 ID，`audio` 是一个原始文件，`parameters` 是参数对象的 JSON 字符串。成功返回 `message`、`artifacts`，相对下载路径按接口地址解析；错误返回非 2xx 和 `error`。仅允许回环地址 `127.0.0.1` 或 `localhost` 的 4173 / 5173 前端跨源调用。

## 4. 输入、输出与参数

三个方法均需 **1 份单声道 WAV**。前端选择项均以字符串传递。

| 方法 | 文件限制 | 参数、默认值及作用 | 结果 |
|---|---|---|---|
| A018 | 非静音，5–30 秒，8–48 kHz，≤7 MiB | `action` 默认 `encode`，`decode` 只检测。写入用 `message`，五个 0–255 整数，空格分隔，至多 19 字符，默认 `123 234 111 222 11`；只检测时忽略。 | 写入：`marked.wav` 和 `report.json`；检测：只返回 JSON。|
| A010 | 已登记原始文件，24 kHz，≤1 MiB，字节必须匹配，不能转码或裁剪 | `steps` 为优化步数，默认 `1`；仅默认短句可选 `10`。 | `protected.wav` 和包含耗时、峰值变化、信噪比及摘要的 JSON。|
| A002 | 非静音，1–30 秒，16 kHz，≤7 MiB | `variant` 默认 `wavlm`，可选 `hubert`，切换生成器权重。 | `processed.wav` 和诊断 JSON。波形可能有直流偏移及削波，请低音量试听；饱和比例不是防护成功率。|

## 5. 环境与安装

- 本地：Windows、Node.js 24、Python 3.10，三个同级 Conda 环境，CPU 推理，不需要 CUDA。最低硬件需求未实测。依赖快照：[silentcipher · torch 2.0.0](algorithms/voiceshield/envs/silentcipher.txt)、[safespeech · torch 2.3.1](algorithms/voiceshield/envs/safespeech.txt)、[mimicblocker · torch 2.6.0](algorithms/voiceshield/envs/mimicblocker.txt)。
- 华为云：Ubuntu 22.04，ECS `ac9s.xlarge.4`，4 vCPU、16 GiB 内存、100 GiB 系统盘。通过 SSH 私有转发访问课程前后端，tmux 保持服务。三种方法都在云上运行过；这不表示提供长期在线地址。
- 权重：[Sony/SilentCipher](https://huggingface.co/Sony/SilentCipher)、[Bert-VITS2](https://huggingface.co/OedoSoldier/Bert-VITS2-2.3)、[DeBERTa](https://huggingface.co/microsoft/deberta-v3-large) 和第二节 Mimic Blocker 固定提交中的 `model/checkpoints`。请先确认使用范围，按[九项资源清单](algorithms/voiceshield/docs/model_inventory.json)校验路径、字节数及 SHA-256。资源合计约 1.62 GB，不含环境和样例。

**网盘安装**：完成[安装说明](algorithms/voiceshield/SETUP.md)第 1 节后，将第 1 节表格中的 `VoiceShield-Models-9.zip` 解压到临时目录。将包内 `projects/` 和 `weights/` 合并到仓库的 `algorithms/voiceshield/` 下，确保没有额外的压缩包同名目录。遇到同名文件先核对摘要，不要覆盖已有工程。继续执行安装说明第 2–4 节，获取源码、生成特征并自检。模型校验预期输出 `9 1619916851`。

压缩包 SHA-256：`f1f48e45979a5465a7c4de60fe2c450822d4f4051564d277ca34314ef027a912`。

**不使用网盘时**，从仓库根目录开始，按[安装与自检步骤 1–4](algorithms/voiceshield/SETUP.md)从上游获取资源。首次安装仍需联网获取依赖。仅运行 `npm` 不能启动算法。Windows 快照不是 Ubuntu 锁文件。

## 6. 启动与运行

从仓库根目录执行以下 PowerShell 命令；每条成功后再继续。四份 SafeSpeech 样例已随仓库提供，无需另行生成。

```powershell
npm install --no-package-lock
npm test
npm run build
conda run -n silentcipher python -B -X utf8 algorithms/voiceshield/scripts/start_course.py --check
conda run -n silentcipher python -B -X utf8 algorithms/voiceshield/scripts/start_course.py --smoke
conda run --no-capture-output -n silentcipher python -B -X utf8 algorithms/voiceshield/scripts/start_course.py
```

[统一启动器](algorithms/voiceshield/scripts/start_course.py)检查构建与样例，`--check` 不监听端口，`--smoke` 短暂访问回环页面后退出，均不等同于模型推理。最后一条同时提供页面和后端，打开 <http://127.0.0.1:4173/>。若需热更新，保留后端，在另一终端从仓库根目录执行 `npm run dev`，访问 <http://127.0.0.1:5173/>。按 `Ctrl+C` 停止对应进程。不要将开发端口直接开放到公网。

**第一次处理**：方法集合 → SilentCipher → 用样例试一试 → 保留默认消息，写入并验证 → 下载 `marked.wav` → 重新选取刚下载的文件，切换“只检测” → 对照 `report.json` 内五个数字。若未检测到，按本次结果记录，不把未恢复计为零误码。其余方法见下表。

## 7. 样例与实际结果

| 方法 | 输入 → 对应输出 | 参数与核查重点 |
|---|---|---|
| A018 · 15 秒自制扫频 | [输入 WAV](public/samples/local_silentcipher/input.wav) → [写入后 WAV](public/samples/local_silentcipher/marked.wav) · [结果 JSON](public/samples/local_silentcipher/report.json) | `encode`，`123 234 111 222 11`。独立读回一致，BER 0%，置信度 0.6571，SDR 48.88 dB。|
| A010 · LibriTTS | [短句输入](public/samples/local_safespeech/input.wav) → [短句输出](public/samples/local_safespeech/protected.wav)；[长句输入](public/samples/local_safespeech/long.wav) → [长句输出](public/samples/local_safespeech/long-protected.wav) | `steps=1`，短句 SNR 28.94 dB，长句 27.20 dB。切换录音后重新点“用样例试一试”。 |
| A002 · 6 秒自制正弦音 | [220 Hz 输入](public/samples/local_mimic_blocker/tone.wav) → [对应的实际诊断报告图](public/samples/local_mimic_blocker/report.png) | `variant=wavlm`，96,000 个采样点，饱和比例 100%。内置图为历史诊断；当前课程接口重新计算并同时返回 WAV 和 JSON。|

**云端交互记录**（不同于上表的默认参数）：扫频音写入 `20 26 12 22 66`，下载重传后五字节一致，置信度 0.6254、SDR 48.86 dB、BER 0%。SafeSpeech 短句 1 / 10 步优化耗时 2.44 / 9.51 秒，SNR 为 28.94 / 11.12 dB；长句单步 8.96 秒、27.20 dB。Mimic Blocker 两套生成器对上述正弦音前向耗时约 0.130 / 0.133 秒，均返回可下载音频，削波比例为 0%。这些是单次记录，不含网络及全部初始化耗时。

## 8. 验证与已知限制

- **A018**：[33 组置零实验](algorithms/voiceshield/evidence/measurements.csv)。同一条官方示例录音，写入前改变置零比例和位置，含基准共 17 组全对、3 组有误码、13 组未恢复。未恢复时 BER 留空；没有推导通用阈值。
- **A010**：[两条语音的 17 次历史运行](algorithms/voiceshield/evidence/trial_summary.json)。短句本地 1 / 10 / 200 步 SNR 约 28.94 / 11.20 / 9.02–9.05 dB。200 步只作离线对照；此后同一说话人的第三句约 3.21 秒，单步优化耗时 7.46 秒，SNR 27.68 dB。`G_0.pth` 缺 `emb_g.weight`，按原加载策略保留初始化（种子 42）；该层参与前向，影响未量化。未独立训练下游合成模型，音质变化不是防护率。
- **A002**：[作者样例四指标复算](algorithms/voiceshield/evidence/metrics.json)。七组共 980,459 点，两套生成器分别量化为 PCM16 后均与作者处理音逐点一致。说话人相似度阈值 0.328，PSR 7/7、ASR 6/7、PESQ-WB 3.7614、STOI 0.9412。转换音来自作者，未独立重跑 FreeVC。另在 LibriSpeech 上按 40 人每人 5 句独立取样，两套权重共 400 次推理，每套 28,759,841 点均与固定减 22,938 再限幅的整数基线一致。原音与处理音的 PSR 200/200、PESQ-WB 3.7939、STOI 0.9827；这批数据未测转换后 ASR。两组数据不能混合计算防护率。
- **边界与清理**：本地和云端均验证过原工程，但未验证这份仓库在全新机器端到端安装成功。实时推理需先准备模型依赖、权重和标注特征。用户取消前端等待不保证服务端停止，A002 / A010 子进程超时 60 / 180 秒。结果在内存中最多保留最近 12 次，链接有效期不超过 10 分钟，后续发布清理过期项，重启失效。A010 另写入 `algorithms/voiceshield/results/A010/<运行编号>/`，仅在确认后清理自身生成的运行目录，保留资源索引、标注和特征。不要提交构建产物或用户上传的文件。

## 9. 附加文档

[安装、自检与故障排查](algorithms/voiceshield/SETUP.md) · [算法适配代码](algorithms/voiceshield/scripts) · [实验数据](algorithms/voiceshield/evidence) · [原平台说明](PLATFORM.md) · [使用说明](docs/使用说明.md) · [贡献说明](CONTRIBUTING.md) · [接入规范](docs/算法接入规范.md) · [提交指南](docs/算法提交指南.md) · [小组模板](docs/小组README模板.md) · [自查清单](docs/接入自查清单.md) · [PR 模板](.github/pull_request_template.md)
