# 第A036组：Voice Guard 语音隐私主动防御

[在线体验](https://miruikediyikeai.github.io/voice-guard-a036/) · [下载 WPS 答辩 PPT（内嵌音频）](https://raw.githubusercontent.com/Abyss-sword/Voice-Guard/codex/huawei-ecs-reproduction/deliverables/A036-Voice-Guard-WPS.pptx) · [实验报告](https://github.com/Abyss-sword/Voice-Guard/blob/codex/huawei-ecs-reproduction/deliverables/石锐杰2665_张书瑞1984_Voice%20Guard.pdf) · [推理权重（120 MB，需云主机在线）](https://121.36.97.231/downloads/VoiceGuard-A036.zip)

演示页和样例由 GitHub Pages 托管，云主机关机仍可试听。先听「本人录音」和「模仿结果」两组离线对照。在线试跑时切到「谱投影 · p225」，点「用样例试一试」，选择「原始 VG」和「快速模式」，再点「开始处理」。

模型权重：[百度网盘下载](https://pan.baidu.com/s/1LGt1YAlMahOmymow0jpfCw?pwd=9ibs)，提取码：9ibs。SHA-256：b3ba15f216ee5cfe07811e984ba1281db923c643c13194a93a307eade451e47a。华为云直链仍用于实时服务，实例关机时不提供下载。

## 1. 小组与项目

我们在用户发布的单人录音中加入小幅扰动，目标是保留说话内容和本人的音色，同时让语音转换模型更难模仿本人。

| 信息 | A036 组 |
| --- | --- |
| 选题 | Voice Guard 语音隐私主动防御 |
| 石锐杰（2665，组长） | [miruikediyikeai](https://github.com/miruikediyikeai)，算法复现、华为云部署、平台接入和验证 |
| 张书瑞（1984） | [Abyss-sword](https://github.com/Abyss-sword)，论文分析、算法复现和实验设计 |
| 方法 ID | `group_a036_voice_guard`，见[配置](public/methods/group_a036_voice_guard.json)和[索引](public/methods/index.json) |
| 提交分支 | [Abyss-sword/algorithm_research_frontend · group_a036_submission](https://github.com/Abyss-sword/algorithm_research_frontend/tree/group_a036_submission) · [课程 PR #7](https://github.com/lym-lab/algorithm_research_frontend/pull/7) |

## 2. 论文与代码来源

- Jingyang Li 等，IJCAI 2023：[Voice Guard: Protecting Voice Privacy with Strong and Imperceptible Adversarial Perturbation in the Time Domain](https://www.ijcai.org/proceedings/2023/535)。
- 方法参考：[作者代码 bd7bc56](https://github.com/WHUB401/Voice-Guard/tree/bd7bc56ab8c2b9607e7e6e873e24c0b5b9ce9c86)、[AdaIN-VC d1cad9f](https://github.com/jjery2243542/adaptive_voice_conversion/tree/d1cad9fb4eff74ca56714f9a2527124132fb1ed7)（[Apache 2.0](https://github.com/jjery2243542/adaptive_voice_conversion/blob/d1cad9fb4eff74ca56714f9a2527124132fb1ed7/LICENSE)）。
- [本组算法源码 5547796](https://github.com/Abyss-sword/Voice-Guard/tree/55477962fcd1351167517f1f9662b7a9e348c3c7)。样例来自 [CSTR VCTK](https://doi.org/10.7488/ds/2645)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)），经重采样、裁剪、保护和转换，见[来源与文件校验值](public/samples/group_a036_voice_guard/sample-provenance.json)。

## 3. 本组实现内容

| 功能 | 状态 | 实现与验证 |
| --- | --- | --- |
| 论文复现 | 已完成 | [两阶段优化](https://github.com/Abyss-sword/Voice-Guard/blob/55477962fcd1351167517f1f9662b7a9e348c3c7/vguard/attack.py)：先改变模型提取的音色，再用听觉掩蔽控制噪声，选择 `vg` 试听。 |
| 音质改进 | 已完成 | [处理流程](https://github.com/Abyss-sword/Voice-Guard/blob/55477962fcd1351167517f1f9662b7a9e348c3c7/vguard/pipeline.py)：谱投影压低超出掩蔽阈值的噪声；保留首尾可减少轻声词被裁掉的情况。 |
| 合成反馈与自适应预算 | 离线验证完成 | [反馈优化](https://github.com/Abyss-sword/Voice-Guard/blob/55477962fcd1351167517f1f9662b7a9e348c3c7/scripts/trial_alternatives.py)：用试合成结果决定是否替换基线录音。网页提供原始 VG 和谱投影。 |
| 平台接入 | 已完成 | [工作台](src/components/Workbench.jsx)载入样例，[适配器](algorithms/group_a036_voice_guard/adapter.py)处理音频，返回 5 个 WAV 和 1 份 JSON。 |

## 4. 输入、输出与参数

每个字段上传一段 WAV、MP3、FLAC 或 Ogg/Vorbis，限 0.25–8 秒、30 MiB 以内、8–96 kHz，单声道或双声道。

| 输入字段 | 必填 | 用途 |
| --- | --- | --- |
| `defend_audio` | 是 | 要保护的单人录音，提供说话人的音色。 |
| `adv_audio` | 否 | 另一位说话人的录音，提供扰动方向和合成内容。留空时从注册库选取。 |

| 参数 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `method` | select | `vg` 或 `vg-projected`，默认 `vg` | 原始方法或额外做 1000 步谱投影优化 |
| `eps` | number | 0.05，0.02–0.30，步长 0.01 | 控制扰动强度 |
| `fast_mode` | boolean | `true` | 开启时两阶段各 300、200 步，关闭时各 3000、1500 步 |
| `target_speaker` | text | 留空，最多 16 字符 | 自动匹配，或填注册编号，如 `p225` |
| `preserve_context` | boolean | `false` | 开启时接回裁剪区以外的原声 |

| 输出 | 内容 |
| --- | --- |
| `original_trimmed.wav`、`defended.wav`、`delta.wav` | 处理所用原音、保护音和两者的差值 |
| `conv_from_clean.wav`、`conv_from_defended.wav` | 分别参考原音和保护音合成的同一句话 |
| `report.json` | 参数、声纹匹配结果和相似度 |

## 5. 环境与安装

**前端**用 Node.js 22 或 26。使用已部署的华为云接口时，只执行下面这组命令：

```bash
git clone -b group_a036_submission --single-branch https://github.com/Abyss-sword/algorithm_research_frontend.git
cd algorithm_research_frontend
npm install
```

**本地推理**可用 CPU。另开终端，在前端目录的上一级安装 Python 3.11 环境。Windows PowerShell 将 `source` 那行换成 `.\.venv\Scripts\Activate.ps1`。

```bash
git clone -b codex/huawei-ecs-reproduction --single-branch https://github.com/Abyss-sword/Voice-Guard.git
cd Voice-Guard
git checkout 55477962fcd1351167517f1f9662b7a9e348c3c7
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r deploy/requirements.txt
```

华为云实测环境为 Ubuntu 22.04、Tesla T4（15 GiB 可用显存）、PyTorch 2.5.1。CUDA 12.4 版将安装地址末尾的 `cpu` 换成 `cu124`。其他版本见[依赖清单](https://github.com/Abyss-sword/Voice-Guard/blob/55477962fcd1351167517f1f9662b7a9e348c3c7/deploy/requirements.txt)。

## 6. 启动与运行

1. **选择接口**。默认用 `https://121.36.97.231/api/process`。本地推理时在 `Voice-Guard` 运行 `python scripts/demo.py`（GPU 加 `--device cuda`），首次自动下载并校验 `outputs/VoiceGuard-A036.zip`。若已有推理包，用 `python scripts/demo.py --bundle 文件路径`。看到本地 `/health` 返回 `ok` 后，把[方法配置](public/methods/group_a036_voice_guard.json)的 `adapter.endpoint` 改为 `http://127.0.0.1:8020/process`。
2. **启动前端**。在 `algorithm_research_frontend` 运行 `npm run dev`，打开终端显示的地址，选择「Voice Guard 语音隐私主动防御」。
3. **首次处理**。上传[输入样例](public/samples/group_a036_voice_guard/input.wav)，第二段留空，选 `vg`、`eps=0.05`、快速模式，点「开始处理」。也可以点「用样例试一试」，再切回上述快速参数。
4. **取回结果**。在结果区试听并点击「下载结果」。本地服务把文件放在 `outputs/platform_jobs/<任务编号>/`，确认下载后可删除对应任务目录。

## 7. 样例与实际结果

| 样例 | 输入 | 实际输出 | 参数与观察重点 |
| --- | --- | --- | --- |
| p225_040 | [原音](public/samples/group_a036_voice_guard/input.wav) | [保护音](public/samples/group_a036_voice_guard/output_defended.wav) · [合成音](public/samples/group_a036_voice_guard/output_converted.wav) | `vg-projected`、`eps=0.05`、`target_speaker=p225`，关闭快速模式和首尾保留。保护音匹配 p225，合成音匹配 p246。 |
| p245_098 | [原音](public/samples/group_a036_voice_guard/p245-input.wav) | [自适应保护音](public/samples/group_a036_voice_guard/p245-defended.wav) | 离线实验，保护前后均匹配 p245。 |
| p245_098 × p227_002 | [原音合成](public/samples/group_a036_voice_guard/p245-clean-vc.wav) | [保护音合成](public/samples/group_a036_voice_guard/p245-protected-vc.wav) | 同句转写均正确，GE2E 从 p245 变为 p246。 |

p225 样例用 p226_002 作转换内容。页面第二段留空时由服务选取，合成的句子可能不同。

[试听 p228 三段合成音](https://github.com/Abyss-sword/Voice-Guard/blob/codex/huawei-ecs-reproduction/deliverables/audio/p228-三段合成音.wav)，依次为未保护、快速谱投影和加入合成反馈。三段转写都正确，声纹依次匹配 p228、p228、p230。

固定参数后，从同一批 20 位说话人中各另抽 2 条录音。160 组未保护转换中，46 组同时通过声纹、音质和转写检查。VG 快速复现、快速谱投影、加入合成反馈、再调扰动预算分别防住 4、30、35、38 组（最终 82.6%）。自适应调整比固定预算多防住 3 组，36/40 条发布音合格。此前 200 条回测为 184/213（86.4%），含 40 条开发录音。

运行 `python tools/paired_report.py` 复核新录音四组对照，运行 `python tools/adaptive_report.py docs/evidence/2026-12-13-adaptive2` 复核回测和上轮复测。只需 Python 标准库。

## 8. 验证与已知限制

- 2026 年 12 月 12 日，`npm test` 通过 6 项，`npm run build` 成功。Edge 实测上传后 5 段音频均可播放，下载的保护音与接口文件一致。网页声纹只在 20 名注册说话人中匹配，音质和词错误率单独离线评估。
- [华为云健康检查](https://121.36.97.231/api/health)返回 `status: ok` 时可用。实例需开机，首次快速样例在 T4 上计算约 26 秒；服务串行处理，排队和 CPU 推理需要更长时间。
- 取消只结束浏览器等待，已开始的计算可能继续。处理结束后删除临时上传文件，失败任务自动清理。成功结果保留至服务管理员手动清理，清理后下载链接失效。

## 9. 附加文档

- [实验分析与逐组评分](https://github.com/Abyss-sword/Voice-Guard/blob/codex/huawei-ecs-reproduction/docs/39_新录音四组对照.md) · [报告源码、讲稿与复核材料](https://github.com/Abyss-sword/Voice-Guard/tree/codex/huawei-ecs-reproduction/deliverables) · [浏览器验证记录](https://github.com/Abyss-sword/Voice-Guard/blob/codex/huawei-ecs-reproduction/docs/evidence/2026-12-12-expanded/browser-verification.json)
- [模型来源与校验值](https://github.com/Abyss-sword/Voice-Guard/blob/codex/huawei-ecs-reproduction/docs/32_资源索引与恢复.md) · [接口说明](https://github.com/Abyss-sword/Voice-Guard/blob/codex/huawei-ecs-reproduction/platform/README-group.md) · [云端部署](https://github.com/Abyss-sword/Voice-Guard/blob/codex/huawei-ecs-reproduction/deploy/README.md)
- [平台使用说明](docs/使用说明.md) · [算法接入规范](docs/算法接入规范.md) · [接入自查](docs/接入自查清单.md) · [提交指南](docs/算法提交指南.md) · [小组 README 模板](docs/小组README模板.md) · [贡献说明](CONTRIBUTING.md)
