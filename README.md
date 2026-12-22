# A036 · Voice Guard 语音隐私主动防御

Voice Guard 在录音发布前加入轻微扰动，让语音转换模型更难模仿说话人。上传一段单人录音，就能对比处理前后的原声，以及模型用这两段录音合成的同一句话。

[在线试听](https://miruikediyikeai.github.io/voice-guard-a036/) · [本机运行](#本机运行) · [实验结果](#样例与实验复核)

[百度网盘权重](https://pan.baidu.com/s/1LGt1YAlMahOmymow0jpfCw?pwd=9ibs)（提取码 `9ibs`） · [课程 PR #7](https://github.com/lym-lab/algorithm_research_frontend/pull/7) · [实验报告](https://github.com/Abyss-sword/Voice-Guard/blob/ae7dd0450ff9f48f6d827abbc16627e2ec2be198/deliverables/双人答辩定稿/石锐杰2665_张书瑞1984_Voice%20Guard.pdf) · [答辩 PPT](https://github.com/Abyss-sword/Voice-Guard/blob/ae7dd0450ff9f48f6d827abbc16627e2ec2be198/deliverables/A036-Voice-Guard-WPS.pptx)

用 CPU 就能在本机运行。也可以把模型放在 Linux 服务器上，在本地浏览器里试听。[云端部署指南](docs/A036-cloud.md)介绍了 GPU 环境、SSH 端口转发和可选的 HTTPS 配置。

[双人讲稿](https://github.com/Abyss-sword/Voice-Guard/blob/ae7dd0450ff9f48f6d827abbc16627e2ec2be198/deliverables/石锐杰_线上答辩讲稿.md) · [答疑 PPT](https://github.com/Abyss-sword/Voice-Guard/blob/ae7dd0450ff9f48f6d827abbc16627e2ec2be198/deliverables/A036-Voice-Guard-答疑.pptx) · [五组复核包](https://github.com/Abyss-sword/Voice-Guard/blob/ae7dd0450ff9f48f6d827abbc16627e2ec2be198/deliverables/VoiceGuard-A036-五组复核.zip)

## 本机运行

需要 Git、64 位 Python 3.12 和 Node.js 22 或 26（含 npm）。首次运行需要联网下载依赖和算法源码。

### 第一步 · 获取代码和权重

```sh
git clone --depth 1 --branch group_a036_submission https://github.com/Abyss-sword/algorithm_research_frontend.git
cd algorithm_research_frontend
```

下载 `VoiceGuard-A036.zip`（约 120 MB），放在仓库根目录，与 `package.json` 同级。保留压缩包，启动时会自动解压。

### 第二步 · 终端 A 启动推理服务

**Windows PowerShell**。若 `py` 不可用，先用 `python --version` 确认是 3.12，再把第一行的 `py -3.12` 换成 `python`。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r algorithms/group_a036_voice_guard/requirements.txt
.\.venv\Scripts\python.exe algorithms/group_a036_voice_guard/local.py
```

**Linux x86-64**。先装 CPU 版 PyTorch，避免安装 CUDA 运行库。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r algorithms/group_a036_voice_guard/requirements.txt
.venv/bin/python algorithms/group_a036_voice_guard/local.py
```

[启动脚本](algorithms/group_a036_voice_guard/local.py) 首次运行会下载[算法源码](https://github.com/Abyss-sword/Voice-Guard/tree/ae7dd0450ff9f48f6d827abbc16627e2ec2be198)，将模型和参考录音解压到 `.local-a036/Voice-Guard/`。打开[本机健康检查](http://127.0.0.1:8020/health)，看到 `status` 为 `ok` 后，保留这个终端。

### 第三步 · 终端 B 启动网页

另开终端，进入同一个 `algorithm_research_frontend` 目录。Windows PowerShell 用下面两行，Linux 将 `npm.cmd` 换成 `npm`。

```powershell
npm.cmd ci --no-audit --no-fund
npm.cmd run dev -- --port 5173 --strictPort
```

打开 [Voice Guard 工作台](http://127.0.0.1:5173/#/methods/group_a036_voice_guard)。页面应显示“推理接口 · 127.0.0.1:8020”。通过 `localhost` 或 `127.0.0.1` 访问时，前端默认连接本机服务。要切换到其他机器，请设置 [`VITE_A036_ENDPOINT`](docs/A036-cloud.md)。

### 第四步 · 处理一段录音

1. 选择「谱投影 · p225」，点击「用样例试一试」。页面会载入 `input.wav` 和快速谱投影参数。保留默认值，第二段录音留空。
2. 点击「开始处理」。在 i5-1240P 笔记本上，首次 CPU 运行约需 9 分钟。页面会显示当前进度。
3. 结果区会出现 5 段音频和 `report.json`。先听原音和保护音，再听两段模仿音。若提示“原音合成时已不匹配该声纹”，表示模型在保护前就没能模仿本人，这次结果不能计为防护成功。

想试自适应谱投影，可以改选「模仿结果 · p234」，再点一次「用样例试一试」。页面会同时载入本人录音 `p234_116` 和参考句 `p226_004`。运行后比较两段 VC 转换结果，留意后半句 “a big toy frog for the kids”。上传自己的录音时，说话人编号留空即可。

结果保存在 `.local-a036/Voice-Guard/outputs/platform_jobs/<任务编号>/`，其中包含原音。下载后可以删除对应目录。取消等待不会中断已开始的计算。两个终端分别按 `Ctrl+C` 停止服务。下次启动只需执行各自的最后一条命令。

## 常见问题

| 现象 | 处理办法 |
| --- | --- |
| 找不到权重包 | 检查文件名和位置，也可在启动命令末尾加 `--bundle "D:\模型\VoiceGuard-A036.zip"`。 |
| 首次获取后端源码失败 | 恢复 GitHub 连接后重新执行启动命令。若已有指定提交的算法 Git 仓库，可追加 `--source "D:\course\Voice-Guard"`，结果会保存在该仓库下。 |
| `No matching distribution` 或 `ModuleNotFoundError` | 使用 64 位 Python 3.12 创建独立环境，安装与启动都使用同一个 `.venv` 下的 Python。请勿直接运行适配器文件。 |
| 页面能试听却无法计算 | 先查 `http://127.0.0.1:8020/health`，再确认浏览器地址是 `127.0.0.1:5173`。若 5173 被占用，可换成 5174 并相应修改网页地址。 |
| 如何复核 82.6% | 见[实验复核](#样例与实验复核)。网页显示的是单次声纹相似度。 |

## 项目信息

| 信息 | A036 组 |
| --- | --- |
| 选题 | Voice Guard 语音隐私主动防御 |
| 石锐杰（2665，组长） | [miruikediyikeai](https://github.com/miruikediyikeai)，算法复现、华为云部署、实验设计与验证 |
| 张书瑞（1984） | [Abyss-sword](https://github.com/Abyss-sword)，论文分析、算法复现和前端接入 |
| 方法 ID | `group_a036_voice_guard`，见[配置](public/methods/group_a036_voice_guard.json)和[索引](public/methods/index.json) |
| 提交分支 | [Abyss-sword/algorithm_research_frontend · group_a036_submission](https://github.com/Abyss-sword/algorithm_research_frontend/tree/group_a036_submission) · [课程 PR #7](https://github.com/lym-lab/algorithm_research_frontend/pull/7) |

## 论文与代码来源

- Jingyang Li 等，IJCAI 2023：[Voice Guard: Protecting Voice Privacy with Strong and Imperceptible Adversarial Perturbation in the Time Domain](https://www.ijcai.org/proceedings/2023/535)。
- 方法参考：[作者代码 bd7bc56](https://github.com/WHUB401/Voice-Guard/tree/bd7bc56ab8c2b9607e7e6e873e24c0b5b9ce9c86)、[AdaIN-VC d1cad9f](https://github.com/jjery2243542/adaptive_voice_conversion/tree/d1cad9fb4eff74ca56714f9a2527124132fb1ed7)（[Apache 2.0](https://github.com/jjery2243542/adaptive_voice_conversion/blob/d1cad9fb4eff74ca56714f9a2527124132fb1ed7/LICENSE)）。
- [算法源码 ae7dd04](https://github.com/Abyss-sword/Voice-Guard/tree/ae7dd0450ff9f48f6d827abbc16627e2ec2be198)。样例来自 [CSTR VCTK](https://doi.org/10.7488/ds/2645)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)），经重采样、裁剪、保护和转换，见[样例来源](public/samples/group_a036_voice_guard/sample-provenance.json)。

## 实现

我们复现了论文的[两阶段优化](https://github.com/Abyss-sword/Voice-Guard/blob/ae7dd0450ff9f48f6d827abbc16627e2ec2be198/vguard/attack.py)，并在此基础上做了三项改动。

- **谱投影**限制各时频点的扰动强度。输出时恢复录音首尾，减少轻声词被误剪的情况。
- **合成反馈**让模型先模仿几句话，再根据模仿音的声纹调整扰动。
- **自适应预算**对仍容易被模仿的录音放宽扰动上限。复核后，只有模仿更难且发布音仍匹配本人，才采用新版。

[推理流程](https://github.com/Abyss-sword/Voice-Guard/blob/ae7dd0450ff9f48f6d827abbc16627e2ec2be198/vguard/online.py) · [网页工作台](src/components/Workbench.jsx) · [接口适配器](algorithms/group_a036_voice_guard/adapter.py)

## 输入、输出与参数

每个字段上传一段 WAV、MP3、FLAC 或 Ogg/Vorbis，限 0.25–8 秒、30 MiB 以内、8–96 kHz，单声道或双声道。

| 输入字段 | 必填 | 用途 |
| --- | --- | --- |
| `defend_audio` | 是 | 要保护的单人录音，提供说话人的音色。 |
| `adv_audio` | 否 | 另一位说话人的录音，提供扰动方向和合成内容。留空时从注册库选取。 |

| 参数 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `method` | select | `vg`、`vg-fast`、`vg-feedback`、`vg-adaptive`，网页默认最后一项 | 原始 VG、快速谱投影、合成反馈或自适应预算 |
| `eps` | number | 0.05，0.02–0.30，步长 0.01 | 控制扰动强度 |
| `fast_mode` | boolean | `true` | 开启时第一阶段 300 步，第二阶段每轮最多 200 步。关闭后分别为 3000、1500 步 |
| `target_speaker` | text | 留空，最多 16 字符 | 留空使用本次上传原音作参考。已注册样例可填 `p234` |
| `preserve_context` | boolean | 网页默认 `true` | 开启时接回裁剪区以外的原声 |

| 输出 | 内容 |
| --- | --- |
| `original_trimmed.wav`、`defended.wav`、`delta.wav` | 处理所用原音、保护音和两者的差值 |
| `conv_from_clean.wav`、`conv_from_defended.wav` | 分别参考原音和保护音合成的同一句话 |
| `report.json` | 参数、阶段耗时、ECAPA 相似度、候选筛选结果和扰动预算 |

## 样例与实验复核

| 样例 | 输入 | 实际输出 | 参数与观察重点 |
| --- | --- | --- | --- |
| p225_040 | [原音](public/samples/group_a036_voice_guard/input.wav) | [保护音](public/samples/group_a036_voice_guard/output_defended.wav) · [合成音](public/samples/group_a036_voice_guard/output_converted.wav) | `vg-projected`、`eps=0.05`、`target_speaker=p225`，关闭快速模式和首尾保留。保护音匹配 p225，合成音匹配 p246。 |
| p234_116 | [原音](public/samples/group_a036_voice_guard/p234-input.wav) | [自适应保护音](public/samples/group_a036_voice_guard/p234-defended.wav) | 网页实跑，保护前后均匹配 p234。 |
| p234_116 × p226_004 | [原音合成](public/samples/group_a036_voice_guard/p234-clean-vc.wav) | [保护音合成](public/samples/group_a036_voice_guard/p234-protected-vc.wav) | [参考句](public/samples/group_a036_voice_guard/p226-content.wav)不变，两段合成音转写都正确，ECAPA 相似度从 0.579 降到 0.065。 |

以上为预先生成的试听样例。p225 的 `vg-projected` 是早期额外细化 1,000 步的配置，首次本地运行使用 `vg-fast`，结果可以不同。p225 试听样例用 p226_002 作转换内容。页面第二段留空时由服务选取，合成的句子可能不同。

[试听 p228 三段合成音](https://github.com/Abyss-sword/Voice-Guard/blob/codex/huawei-ecs-reproduction/deliverables/audio/p228-三段合成音.wav)，依次为未保护、快速谱投影和加入合成反馈。三段转写都正确，声纹依次匹配 p228、p228、p230。

### 增加迭代步数有多大帮助？

同一批 20 名说话人各取两段新录音，每段配四句话。160 组中，46 组在保护前能成功模仿本人。以下五组配置共用这 46 组对照。网页的「原始 VG」对应前两行，关闭快速模式即可切换到完整步数。

| 方法 | 完整防护 | 发布音合格 | 发布音预测 MOS | 发布音平均词错误率 |
| --- | ---: | ---: | ---: | ---: |
| VG 快速步数 | 4/46（8.7%） | 3/40 | 2.879 | 24.91% |
| VG 完整步数 | 6/46（13.0%） | 4/40 | 2.931 | 28.87% |
| 快速谱投影 | 30/46（65.2%） | 36/40 | 4.051 | 1.67% |
| 加入合成反馈 | 35/46（76.1%） | 36/40 | 4.038 | 1.67% |
| 自适应谱投影与合成反馈 | 38/46（82.6%） | 36/40 | 4.024 | 1.67% |

把原始 VG 从 300 步和每轮 200 步提高到 3,000 步和每轮 1,500 步，每条录音的平均优化时间从 32.4 秒增至 186.3 秒。多防住的两组来自同一条录音。完整步数下仍只有 4 条发布音合格。后三种配置都有相同的 36 条发布音达标，反馈和预算调整让防护成功数从 30 组增至 38 组。

要从逐组记录重新统计结果，首次启动后在前端仓库根目录运行以下命令。Windows 可将 `python` 换成 `py -3.12`，Linux 可换成 `python3.12`。脚本只依赖 Python 标准库。

```sh
cd .local-a036/Voice-Guard
python tools/paired_full_report.py --read docs/evidence/2026-12-13-blind/vg-full.json
```

`original` 下的 `vg`、`projection`、`feedback`、`adaptive` 应分别为 4、30、35、38 组成功，`full` 下的 `success` 为 6。网页实际运行单条推理，使用 ECAPA 比较声纹。重新生成整批实验还需要完整语料和独立评价模型，详见[五组实验说明](https://github.com/Abyss-sword/Voice-Guard/blob/ae7dd0450ff9f48f6d827abbc16627e2ec2be198/docs/40_VG完整步数对照.md)。

## 运行环境与测试

- [Windows 11 CPU 测试](algorithms/group_a036_voice_guard/local-check.json)使用 i5-1240P、24 GB 内存、Python 3.12.14、PyTorch 2.5.1 CPU 和 Node.js 26.14.0。另有 [Ubuntu 22.04 测试记录](algorithms/group_a036_voice_guard/ubuntu-check.json)。
- 依赖见 [Python 清单](algorithms/group_a036_voice_guard/requirements.txt) 和 [npm 锁文件](package-lock.json)。在前端根目录运行 `npm test` 和 `npm run build` 可检查测试和构建结果。
- 在线演示可以直接试听预录样例。在线处理需要云主机运行，本地处理不受影响。

## 相关资料

- [实验分析与逐组评分](https://github.com/Abyss-sword/Voice-Guard/blob/codex/huawei-ecs-reproduction/docs/40_VG完整步数对照.md) · [报告源码、讲稿与复核材料](https://github.com/Abyss-sword/Voice-Guard/tree/codex/huawei-ecs-reproduction/deliverables) · [浏览器验证记录](https://github.com/Abyss-sword/Voice-Guard/blob/codex/huawei-ecs-reproduction/docs/evidence/2026-12-12-expanded/browser-verification.json)
- [模型与数据来源](https://github.com/Abyss-sword/Voice-Guard/blob/codex/huawei-ecs-reproduction/docs/32_资源索引与恢复.md) · [接口说明](https://github.com/Abyss-sword/Voice-Guard/blob/codex/huawei-ecs-reproduction/platform/README-group.md) · [云端部署](docs/A036-cloud.md)
- [平台使用说明](docs/使用说明.md) · [算法接入规范](docs/算法接入规范.md) · [接入自查](docs/接入自查清单.md) · [提交指南](docs/算法提交指南.md) · [小组 README 模板](docs/小组README模板.md) · [贡献说明](CONTRIBUTING.md)
