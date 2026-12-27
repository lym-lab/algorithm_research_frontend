# 第A021组-VoiceMark 语音水印与来源核验

将 16 位编号写入语音，下载处理后的 WAV，再上传独立检测。若提供项目登记表，系统还会判断读出的编号是否对应唯一一条记录。

[方法配置](public/methods/voicemark_a021.json) · [服务代码](algorithms/voicemark_a021/server.py) · [模型与复现实验](https://github.com/xhl123XHL352/VoiceMark-BitCS/tree/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72) · [匹配成功截图](algorithms/voicemark_a021/course-verified.png) · [转复核截图](algorithms/voicemark_a021/course-review.png)

**[华为云部署与验证](#华为云部署与验证)** · 课程接口写入回读和 Demo 接口独立检测均为 16/16，登记表第 2 行唯一匹配。

### 快速复核

[主工程 08b6f38](https://github.com/xhl123XHL352/VoiceMark-BitCS/tree/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72) 已集成当前课程页面、原八页演示和独立水印工作台。[模型与运行环境](https://pan.baidu.com/s/1ozKwF1zpKbVXbvZ5ReEwKw?pwd=8181)的提取码为 `8181`。已有 Python 环境时只需 A 组 02 核心权重。Windows 便携安装使用 A 组 02 和 03，详见[安装与核验步骤](https://github.com/xhl123XHL352/VoiceMark-BitCS/blob/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72/RELEASE.md)。

安装完成后，从主工程根目录运行 `python -B run_course.py --open course`。在另一终端执行 `python -B check_service.py` 可核对课程表单写入、WAV 下载和独立检测。下面的第 5–7 节适合从本提交分支运行前端源码。

## 1. 小组与选题

| 项目 | 说明 |
| --- | --- |
| 组号 | 第A021组 |
| 课程选题 | A021 VoiceMark，零样本语音克隆后的水印恢复与来源归属 |
| 组长 | 辛宏磊（[xhl123XHL352](https://github.com/xhl123XHL352)），水印写入与检测、音频编辑、来源核验 |
| 组员 | 于瀚博（[Hamburger-yhb](https://github.com/Hamburger-yhb)），语音克隆、句式对照和音质评测 |
| 方法 ID | `voicemark_a021` |
| 课程前端 | [本组 Fork](https://github.com/xhl123XHL352/algorithm_research_frontend) · [提交分支 voicemark_submission](https://github.com/xhl123XHL352/algorithm_research_frontend/tree/voicemark_submission) · 基于[课程平台 bc0f399](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7) |

## 2. 论文与来源

- Li 等，Interspeech 2025，[VoiceMark: Zero-Shot Voice Cloning-Resistant Watermarking Approach Leveraging Speaker-Specific Latents](https://www.isca-archive.org/interspeech_2025/li25g_interspeech.pdf)。
- [作者公开模型与推理脚本 a22fdf3](https://huggingface.co/spaces/haiyunli/VoiceMark/tree/a22fdf3a853d75ef0b7ca0096c90a5cd8ffef274)。复现仓库保留[上游来源与 GPL 许可标记](https://github.com/xhl123XHL352/VoiceMark-BitCS/blob/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72/code/assets/voicemark/README.md)，各第三方组件按各自许可使用。
- 样例来自 [LibriSpeech test-clean](https://www.openslr.org/12/)，© 2014 Vassil Panayotov，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。将 FLAC 转为 16 kHz 单声道 PCM16 WAV，用本组接口写入水印。录音编号见第 7 节。

## 3. 本组实现

- 复现预训练 VoiceMark 的水印写入与检测，评估 4,600 对原音及水印音，另有三种克隆器的小样本对照。采用现有模型，无需重新训练。
- 在检测分数达到 0.01 的基础上，要求 16 位编号在所给登记表中完全一致且仅出现一次，拒绝近似或并列归属。公开的[逐轮对照数据](https://github.com/xhl123XHL352/VoiceMark-BitCS/blob/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72/results/registry/paired_seeds.csv)展示误认与拒识的取舍。
- 将本组[推理函数](https://github.com/xhl123XHL352/VoiceMark-BitCS/blob/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72/code/live.py)接到课程平台的表单与结果下载接口，保留原有示例和公共组件。平台可核验新录音或已有克隆录音，未提供在线克隆合成。

## 4. 输入、参数和结果

| 字段 | 控件 | 约束与含义 |
| --- | --- | --- |
| `audio` | 音频文件 | 必填，1 个 WAV，2–30 秒，最大 8 MiB。单声道或双声道，取第一声道。支持 8、12、16、22.05、24、32、44.1、48 kHz，统一转为 16 kHz |
| `action` | 下拉选择 | 默认 `embed` 写入并回读，`detect` 只检测 |
| `bits` | 文本 | 默认 `0000100001000001`。写入必填，须为 16 位二进制文本。检测时可留空，填写则显示一致位数 |
| `registry` | 多行文本 | 默认空。按行或空格分隔，最多 100 个 16 位编号、2,000 个字符。按输入顺序从 1 计数，重复编号保留 |

表单向 `POST /process` 发送 multipart 文件、`method_id` 及 JSON 字符串 `parameters`。成功后返回 `message` 和 `artifacts`。写入可下载 `marked.wav`（PCM16）与 `report.json`，检测只返回 JSON。报告的 `bits` 是预测值，`correct` 是逐位相同数量，`score` 是整句分数。`registry_row` 为匹配行号，0 表示拒绝归属，null 表示未启用登记核验。前端还可下载本次参数记录。

### 延伸实验

配音项目登记表中可能出现重号，课程接口要求唯一全匹配。独立工作台另外验证了十个固定标签的登记场景。标签两两至少相差 5 位，工作台允许最多 2 位误差且最近标签唯一。以 73 名说话人的 730 组英语录音为例，未登记水印误认从 307 次降至 21 次，已登记正确归属从 712 次降至 707 次。[逐组数据](https://github.com/xhl123XHL352/VoiceMark-BitCS/blob/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72/VoiceMark/data/attribution.csv)与[实验设计](https://github.com/xhl123XHL352/VoiceMark-BitCS/blob/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72/VoiceMark/lab/design.json)可独立复核。

## 5. 安装与准备权重

实测为 Windows 11、Ryzen 9 7940HX、Python 3.10.9、PyTorch / torchaudio 2.5.1 CPU、Node.js 24.11、npm 11.6.1。使用 3 个 CPU 线程，无需显卡或 CUDA。实测服务进程处理两条短样例的峰值工作集约 1.2 GiB，更长输入可能需要更多内存。前端要求 Node.js 22 或更新的 LTS 版本。

从空目录开始时，请指定本组提交分支。Fork 的默认分支保留课程平台原始版本。

```bash
git clone --branch voicemark_submission --single-branch https://github.com/xhl123XHL352/algorithm_research_frontend.git
cd algorithm_research_frontend
```

若已下载提交分支的 ZIP，解压后直接进入含 `package.json` 的目录。下面的命令在前端仓库根目录执行，模型项目单独放在相邻目录。若已有对应版本，可直接使用已有目录并调整路径。

```bash
git clone https://github.com/xhl123XHL352/VoiceMark-BitCS.git ../VoiceMark-BitCS
git -C ../VoiceMark-BitCS checkout --detach 08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72
python -m venv ../vm-env
```

在 Windows PowerShell 中执行 `..\vm-env\Scripts\Activate.ps1`，在 Linux 中执行 `source ../vm-env/bin/activate`，然后安装[推理依赖](https://github.com/xhl123XHL352/VoiceMark-BitCS/blob/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72/code/requirements-core.txt)。

```bash
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r ../VoiceMark-BitCS/code/requirements-core.txt
python -B ../VoiceMark-BitCS/install.py --packages ../packages --kit core --deep
```

运行最后一行前，将[网盘 A 组](https://pan.baidu.com/s/1ozKwF1zpKbVXbvZ5ReEwKw?pwd=8181)的 `VoiceMark-02-core.zip` 存入两个工程同级的 `packages` 目录。安装脚本核验两个模型后，课程接口会直接使用主工程的工作台权重。也可将最后一行替换成 `python -B ../VoiceMark-BitCS/code/prepare.py`，从固定的作者版本获取核心权重。

## 6. 启动与第一次处理

两个终端均在前端仓库根目录执行。第一个终端沿用上一步的 Python 环境。

```bash
python -B algorithms/voicemark_a021/server.py --project ../VoiceMark-BitCS
```

等待终端出现 `VoiceMark ready`，可检查[服务状态](http://127.0.0.1:7861/health)。第二个终端运行前端。

```bash
npm install
npm run dev -- --strictPort
```

1. 打开 [VoiceMark 方法页](http://127.0.0.1:5173/#/methods/voicemark_a021)，或在方法集合里搜索 VoiceMark。
2. 在“唯一匹配”页点“用样例试一试”，再点“开始处理”。检查 16/16 和登记表第 2 行，试听并下载水印 WAV。
3. 在输入区移除原文件，上传刚下载的 WAV，选择“只检测已有录音”，保留相同编号和登记表，再次处理并下载 JSON。
4. 切换为“需要复核”，再次点“用样例试一试”，让表单载入第二组文件与参数。结束时在两个终端分别按 Ctrl+C。

## 7. 本地样例与实测结果

| LibriSpeech 录音编号 | 样例 | 写入编号 | 检测分数 | 回读与登记结果 |
| --- | --- | --- | ---: | --- |
| 2300-131720-0041 | [原音](public/samples/voicemark_a021/original.wav) · [输出](public/samples/voicemark_a021/marked.wav) | `0000100001000001` | 0.6806 | 16/16，匹配第 2 行 |
| 4507-16021-0051 | [原音](public/samples/voicemark_a021/review_input.wav) · [输出](public/samples/voicemark_a021/review_output.wav) | `1011000010011111` | 0.9068 | 14/16，拒绝归属 |

两组均使用 `embed`，登记表第 1 行是另一条样例的编号，第 2 行是该样例的写入编号。第二条的分数更高但有两位出错，说明分数和编号恢复是两个不同问题。这两条是演示用的对照案例，不能用来估计总体准确率。

## 8. 验证与限制

### 华为云部署与验证

2026 年 12 月 28 日，课程前端、八页演示和水印工作台在同一台华为云 ECS 上完成联调。实例使用 2 个虚拟 CPU、4 GiB 内存、Ubuntu 22.04.5 LTS、Python 3.10.12。两个回环端口共用 VoiceMark 和 SpeechTokenizer，推理一次处理一段录音。

| 步骤 | 云端实测 |
| --- | --- |
| 课程接口写入 | 第 7 节第一段录音写入 0000100001000001，回读 16/16 位，唯一匹配登记表第 2 行。 |
| 演示独立检测 | 上传刚下载的 marked.wav，恢复同一编号。连续复检三次，结果与 WAV 摘要一致。 |
| 工作台盲检 | 另一段英语录音写入 0010100011001111。仅上传 WAV，未提供正确编号，读对 16/16 位。 |
| 三路归属 | 未登记录音的分数为 0.7658，公开示例误认 World Peace，改进规则拒绝归属。已登记录音匹配 VoiceMark。 |

[实测原始日志](https://github.com/xhl123XHL352/VoiceMark-BitCS/blob/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72/cloud/cloud-accepted.txt) · [连续三轮](https://github.com/xhl123XHL352/VoiceMark-BitCS/blob/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72/cloud/rapid-checks.txt) · [工作台截图](https://github.com/xhl123XHL352/VoiceMark-BitCS/blob/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72/cloud/studio.png) · [八页 Demo 复检](https://github.com/xhl123XHL352/VoiceMark-BitCS/blob/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72/cloud/demo.png) · [12 月 23 日首次部署记录](algorithms/voicemark_a021/huawei-cloud-inference.png)

![华为云 ECS 三路来源核验](https://raw.githubusercontent.com/xhl123XHL352/VoiceMark-BitCS/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72/cloud/pair.png)

云端通过 SSH 转发访问，录音送往 ECS 处理。课程方法页和八页演示使用 17862，工作台使用 17863。详见[云端验证与复现步骤](https://github.com/xhl123XHL352/VoiceMark-BitCS/blob/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72/DEPLOY.md#华为云实测)。无实例权限时，可按第 5、6 节在本机复核。克隆对照展示预先合成的语音，云端实时运行水印推理。

### 本地验证与运行限制

```bash
npm test
npm run build
```

上述命令可在前端仓库独立运行。服务启动后，在 PowerShell 下执行 `$env:VM_LIVE='1'` 再执行 `npm test`，或在 Linux 下执行 `VM_LIVE=1 npm test`，即可同时运行[真实接口测试](tests/voicemark.test.js)。本机 8 项通过，包含两条 WAV 的重新写入、下载与独立检测。构建通过。另用 Chrome 验证了文件选择、移除、重新上传、参数记录、音频和报告下载，并检查手机宽度布局。

按第 6 节启动的本地服务仅监听 `127.0.0.1:7861`，接受本机 5173 或 4173 端口的前端。访问其他端口需相应修改来源设置与方法配置。短语音在本机网页写入约需 5–7 秒，首次加载可能更慢。每次只处理一条，忙时返回 HTTP 429。取消只停止网页等待，已启动的计算仍会完成。临时输入在处理结束后清除，结果仅在内存保留 15 分钟，最多保留最近 32 组，服务退出即清空。请只处理有权使用的录音。

## 9. 复查入口

[方法索引](public/methods/index.json) · [平台接入规范](docs/算法接入规范.md) · [课程提交指南](docs/算法提交指南.md) · [自查清单](docs/接入自查清单.md) · [原项目运行说明与离线演示](https://github.com/xhl123XHL352/VoiceMark-BitCS/tree/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72) · [分阶段实验指南](https://github.com/xhl123XHL352/VoiceMark-BitCS/blob/08b6f38b64a3d37a8a65e8fe98aeb587fcc4fb72/code/GUIDE.md)
