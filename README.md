# 第 A073 组：MaskMark 音频鲁棒神经水印

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第 A073 组（单人） |
| 选题名称 | MaskMark 音频鲁棒神经水印 |
| 成员 | 邸鹏睿（[asdfacckjs](https://github.com/asdfacckjs)），负责论文复现、训练评测、后端和前端接入 |
| 方法 ID | `group_a073_maskmark` |
| 本组仓库与提交分支 | [本组 Fork](https://github.com/asdfacckjs/algorithm_research_frontend) · [group_a073_submission](https://github.com/asdfacckjs/algorithm_research_frontend/tree/group_a073_submission) |

MaskMark 面向真实和合成语音，通过修改幅度谱嵌入水印，目标是在尽量保留听感的同时，让检测器在压缩、噪声或变速后仍能识别指定密钥。**已在华为云 ModelArts 的 P100 上训练 70,000 步，并在云端 CPU 实例部署和验证了第 20,000 步模型。验收复测可直接在本机 CPU 上运行。**

### 快速入口

- [华为云部署与实测记录](docs/华为云运行说明.md) · [云端返回结果](docs/results/modelarts_cpu.json)。临时实例已释放，没有常驻公网接口。
- [下载推理权重（百度网盘）](https://pan.baidu.com/s/1XKk7IUWTu1DnzF3EGHjsag?pwd=gv6a)，提取码 `gv6a`。将 `maskmark_a073_step20k.pt` 放在仓库根目录的 `models/` 下。第 5 节列出安装和校验命令。
- 不启动服务也可查看[原声](public/samples/group_a073_maskmark/input.wav)、[带印语音](public/samples/group_a073_maskmark/output.wav)、[分析图](public/samples/group_a073_maskmark/analysis.png)和[评测数据](docs/results/)。

1. 完成第 5 节安装后，在 Windows 双击 [启动水印演示.cmd](启动水印演示.cmd)，或按该节命令启动。保留终端窗口。
2. 打开[分步演示](http://127.0.0.1:8000/samples/group_a073_maskmark/studio/index.html#embed)。构建课程前端后，也可从[方法详情](http://127.0.0.1:8000/#/methods/group_a073_maskmark)进入“分步演示”或“运行方法”。
3. 点“使用示例”，选 0 号密钥，点击“嵌入水印”。先把结果送去检测，再把同一条带印语音送去变换。实验模式下可选 MP3 压缩（96 kb/s），也可点“随机变换”，在结果上继续追加。页面列出实际变换顺序。
4. 点击“送去检测”，使用加印时的密钥和阈值 0.73。对照实验可换成原始语音，按同一条件和密钥检测。刷新页面会清空当前会话。结束后在终端按 Ctrl+C 停止服务。

分步演示使用[本机启动器](scripts/launch_maskmark.py)。[HTML 页面](public/samples/group_a073_maskmark/studio/)的加印与检测调用课程平台的 `/process`，两次均传 `attack_type=none`，避免再次变换。音频变换使用 [POST /studio/transform](scripts/studio_transforms.py)，三项处理共用同一个推理服务。

- **实验模式**沿用本组评测参数，可在前一步输出上逐次追加变换，调用 `MaskMarkInference.attack`。18 项条件含 1 项无变换对照、8 种训练内变换和 9 种训练外变换。训练内变换在实验模式下使用评测参数，例如噪声信噪比固定为 10 dB。MP3 和 Ogg Vorbis 均由 FFmpeg 以 96 kb/s 为目标码率编解码，需要命令行可用的 FFmpeg 和对应编码器。无变换对照原样保留输入文件。
  - 加印后可直接点“随机变换”，也可在实验模式的下拉框中选择“随机变换”。每次从 17 种实际变换中等概率抽取并施加一种，各次独立，允许重复。
  - 更换选项会保留本次结果。“追加变换”或“随机追加一种”会处理上一步输出。“从输入重做”会重新处理本页输入。点击“送去检测”沿用最后一次成功的输出和原密钥。单项和连续变换都可试听和下载。
  - 报告的 `input_transform.applied` 按顺序记录实际施加的变换。单项实验的 `condition` 表示实际条件。连续处理时可在 `steps` 中逐步查看，随机选中的步骤有 `random: true`。批量实验仍采用单项评测，连续变换用于演示叠加效果。

- **训练模式**调用 `DifferentiableChannelSimulation`，使用权重中保存的训练参数。从低通滤波、高通滤波、添加噪声、采样点丢失、混响、移调、变速和频谱门控中不放回地抽取 3 种，每种独立以 25% 的概率启用。启用的变换按抽取顺序执行。三项均未启用的概率为 0.75³，约 42.2%，此时沿用原文件。“重新抽取并变换”每次都从本页输入重新开始。报告分别记录候选 `candidates` 和实际启用项 `applied`。

演示按单段音频判断，默认 0.73 对应 512 位中至少匹配 374 位。批量评测按组别和条件分别校准阈值以固定 1% 误报率。前端单条语音的最高匹配率与整组带印语音的检出率分母不同。

## 2. 论文与代码来源

- Patrick O'Reilly, Zeyu Jin, Jiaqi Su, Bryan Pardo. [MaskMark: Robust Neural Watermarking for Real and Synthetic Speech](https://doi.org/10.1109/ICASSP48485.2024.10447253). ICASSP 2024.
- 本组按论文独立实现，未使用作者的训练权重。检测器参考 Pavlović 等人的 [kosta-pmf/dnn-audio-watermarking](https://github.com/kosta-pmf/dnn-audio-watermarking) 六层卷积架构，前置一层带步长卷积，输出每个窗口的 512 位预测。仅参考结构，未引入该仓库代码或绑定其版本。
- [本组算法源码](algorithms/group_a073_maskmark/)对应提交分支的方法配置版本 `1.0.0`。平台沿用 [lym-lab 的前端基线](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7)，见[平台原始 README](docs/平台原始README.md)。
- 平台代码和第三方依赖保留各自的版权与许可条件。样例源自 Yamagishi、Veaux、MacDonald（爱丁堡大学，2019）的 [CSTR VCTK Corpus 0.92](https://doi.org/10.7488/ds/2645)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。将 `p225_002_mic1.flac` 转为单声道 WAV 作为输入，输出为本组模型加印后的版本。完整语料须另行获取。

## 3. 本组实现内容

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 48 kHz 频谱处理、六层 Conformer 嵌入器、七层卷积检测器、64 个固定密钥 | 本机与云端均已验证 | [模型](algorithms/group_a073_maskmark/maskmark/model.py) · [本地冒烟测试](algorithms/group_a073_maskmark/scripts/smoke_test.py) |
| 八种可微变换、AutoClip、混合精度和断点续训 | 正式训练用损失加权，频谱损失系数由 0.01 升至 0.035。未按论文动态平衡 100∶1 的梯度范数 | [训练入口](algorithms/group_a073_maskmark/scripts/train.py) · [后端测试](algorithms/group_a073_maskmark/tests/) |
| 水印嵌入、检测、可视化、同步 HTTP 服务 | 本机与云端均已验证 | [FastAPI 服务](algorithms/group_a073_maskmark/server/app.py) · [样例目录](public/samples/group_a073_maskmark/) |
| 平台表单、样例、文件上传和结果解析 | 已完成本地契约测试 | [方法配置](public/methods/group_a073_maskmark.json) · [模拟 HTTP 测试](tests/group_a073_maskmark.test.js) |
| 华为云 P100 正式训练与真实、合成语音评测 | 已完成 | 70,000 步训练，两组各 18 项评测。演示选用第 20,000 步权重 |
| 推理接口 | ModelArts CPU 实例与本机均通过 HTTP 验证 | [启动脚本](scripts/launch_maskmark.py) · [验证脚本](scripts/verify_maskmark.py) |

## 4. 输入、输出与参数

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 一份音频，建议 WAV、MP3、FLAC 或 OGG | 是 | 非空，最多 25 MiB。其他音频取决于服务端解码能力。无固定时长上限，建议先用短片段。多声道混为单声道，重采样至 48 kHz |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `mode` | select | 默认 `embed_and_verify`，另有 `embed`、`detect` | 嵌入并验证、仅嵌入、仅检测 |
| `key_id` | integer | 0，范围 0–63 | 选择密钥，检测时应与嵌入时一致 |
| `threshold` | number | 0.73，范围 0.5–1，步长 0.01 | 最高窗口匹配率达到阈值即判为检出。表单值覆盖模型校准值 |
| `attack_type` | select | 默认 `none`，可选 `lowpass`、`highpass`、`noise`、`dropout`、`reverb`、`pitch`、`speed`、`gate`、`mulaw`、`clip`、`eq`、`ogg`、`mp3` | 对预览音频施加一次变换，检测使用变换后的音频 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| `output.wav` | WAV | 处理后的试听音频。仅检测模式不嵌入新水印 |
| `analysis.png` | PNG | 波形、频谱及当前模式下可用的掩码或检测图 |
| `report.json` | JSON | 参数、权重加载状态和可用指标。检测时可查分数、误码率与判定 |

## 5. 环境与安装

| 项目 | 配置与状态 |
| --- | --- |
| 本地环境 | Windows、Python 3.10、PyTorch 2.6.0+cu124、FastAPI 0.162.5、SoundFile 0.14.0、Node.js 24.14.1 |
| 计算资源 | 默认 CPU 推理。本地训练冒烟使用 RTX 4060 Laptop GPU（8 GB），正式训练使用 P100（16 GB）。最低内存与显存尚未测定 |
| 依赖 | [requirements.txt](algorithms/group_a073_maskmark/requirements.txt)，MP3、OGG 变换需带 libmp3lame 和 libvorbis 的 FFmpeg |
| 推理权重 | `models/maskmark_a073_step20k.pt`，78,072,946 字节。使用上方网盘链接下载，权重和语料不在 Git 中 |

从仓库外的目录开始，以下命令使用 PowerShell。准备 Python 3.10、Node.js 22 或 24 和 FFmpeg。机器上有多个解释器时，请把 `py -3.10` 换成实际的 Python 3.10。

```powershell
git clone --branch group_a073_submission --single-branch https://github.com/asdfacckjs/algorithm_research_frontend.git
cd algorithm_research_frontend
New-Item -ItemType Directory -Force models
# 把下载的 .pt 文件放到 models 下，再继续
$hash = (Get-FileHash .\models\maskmark_a073_step20k.pt -Algorithm SHA256).Hash
if ($hash -ne 'f6d7574c5e58af62eaa846e97faf1287256e39c16d10bf53234f67249f346a31') { throw '模型文件与提交版本不一致' }

py -3.10 -m venv algorithms\group_a073_maskmark\.venv
$python = ".\algorithms\group_a073_maskmark\.venv\Scripts\python.exe"
& $python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r algorithms/group_a073_maskmark/requirements.txt
npm ci
npm run build
& $python scripts/launch_maskmark.py
```

已有 Python 环境时，可直接用该解释器执行 `python scripts/launch_maskmark.py --checkpoint "权重文件路径"`。Linux 可使用 `python3.10 -m venv algorithms/group_a073_maskmark/.venv`，激活后按上表安装 CPU 版 PyTorch 与依赖，执行相同的 npm 命令和启动脚本。只使用分步演示时可跳过 npm 安装和构建。WB-PESQ 需要另装 `pesq`，缺失时报告中该项为 `null`，不影响水印处理。

启动器优先采用 `--checkpoint`，其次是环境变量 `MASKMARK_CHECKPOINT`，再查找 `models/`。兼容原实验目录，最后会查找仓库上一级的 `p100_v2_result/`。双击启动时可用 `MASKMARK_PYTHON` 指定解释器。浏览器未自动打开时，手动访问 [健康检查](http://127.0.0.1:8000/health)，确认 `checkpoint_loaded` 为 `true`，再进入第 1 节的链接。若端口 8000 已被其他程序占用，请先检查占用进程。

## 6. 验证课程接口

1. 保持上一步的服务运行。在[课程平台](http://127.0.0.1:8000/)选择“内容水印”下的本方法，点“用样例试一试”，保留默认参数，开始处理。开发模式可另开终端运行 `npm run dev`。
2. 也可在仓库根目录另开 PowerShell，执行以下命令。每个结果的相对地址需与服务地址拼接。

```powershell
curl.exe -f http://127.0.0.1:8000/health
curl.exe -f -F 'audio=@public/samples/group_a073_maskmark/input.wav' -F 'method_id=group_a073_maskmark' -F 'parameters={}' http://127.0.0.1:8000/process
```

这里的 `{}` 让服务使用权重自带的校准阈值。前端会显式传入 0.73。[方法配置](public/methods/group_a073_maskmark.json)指向 `http://127.0.0.1:8000/process`。本机启动器把任务文件保存在 `test_results/maskmark/jobs/`，默认一小时后由后续请求触发清理，可设 `MASKMARK_WORK_DIR` 与 `MASKMARK_TTL_SECONDS`。仅运行 `uvicorn server.app:app` 时没有分步变换接口，需要自行配置权重。

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| VCTK p225，3.94 秒 | [input.wav](public/samples/group_a073_maskmark/input.wav) | [output.wav](public/samples/group_a073_maskmark/output.wav) | `embed_and_verify`、密钥 0、权重自带阈值 0.724609375、`none` | 试听前后差异，对照[分析图](public/samples/group_a073_maskmark/analysis.png)和[检测报告](public/samples/group_a073_maskmark/report.json) |

无变换时，示例报告的三个窗口均匹配了 512 位，嵌入信噪比为 34.31 dB。报告使用模型验证时的 371/512 阈值。分步演示的 0.73 需要至少匹配 374 位。对未知录音的误报率仍需另行验证。

### 两组语音的单项评测

用第 20,000 步权重，按说话人划分出的 11 位 VCTK 测试说话人提供了 300 个文件。合成组由 6 个神经 TTS 音色提供 53 个文件。两组各抽取 200 段 2 秒音频，合成组会重复取样。每次选一把密钥，对带印和无印语音施加同一条件。从同组同条件的 200 个无印分数中确定门槛，允许至多 2 次误报。下表为检出率，独立数据上的误报率仍需检验。

| 条件 | 真实语音 | 合成语音 |
| --- | ---: | ---: |
| 无变换 | 100% | 100% |
| MP3，96 kb/s | 100% | 99% |
| 3 kHz 低通 | 45.5% | 37.5% |
| 10 dB 加噪 | 35% | 27% |

带印语音在变换前的平均 SNR 分别为 34.03 和 33.17 dB，平均 WB-PESQ 为 4.44 和 4.41。训练后期干净语音的音质提高，但第 69,000 步模型在 10 dB 加噪后仅检出 4.5% 和 5.5%。本组据此选择第 20,000 步作演示。比较使用过测试结果，尚无独立留出的最终评估集。

- 第 20,000 步的 [真实语音](docs/results/eval_step20k_real.csv)和[合成语音](docs/results/eval_step20k_synth.csv)全部 18 项结果。第 69,000 步的[真实语音](docs/results/eval_best_real.csv)和[合成语音](docs/results/eval_best_synth.csv)用于对照。
- [训练日志摘要](docs/results/metrics.csv) · [训练曲线](docs/figures/training_curves.png) · [鲁棒性对比](docs/figures/real_vs_synth_robustness.png) · [检查点对比](docs/figures/checkpoint_tradeoff.png) · [真实语音无变换 ROC](docs/figures/roc_real_clean.png)

## 8. 验证与已知限制

- 2026 年 12 月 23 日在华为云 ModelArts（北京四，2 vCPU、8 GiB）实测。使用 0 号密钥和 0.73 阈值，原声最高匹配 295 位，带印版、MP3 压缩后、继续高通后均匹配 512 位，与本机结果一致。另检查了 18 项变换的 WAV 返回格式，批量检出率见第 7 节。

在仓库根目录，使用上文定义的 PowerShell 变量 `$python`。若用其他解释器，请相应替换。最后一项需要第 5 节的服务在线且 FFmpeg 可用。

```powershell
npm test
npm run build
& $python -m pytest -q tests/test_studio_transforms.py
Push-Location algorithms/group_a073_maskmark
& .\.venv\Scripts\python.exe -m pytest -q
Pop-Location
& $python scripts/verify_maskmark.py
```

- 已通过 15 项前端测试、4 项分步变换接口测试、62 项算法与后端测试，Vite 构建通过。课程样例可在 CPU 上完成加印、检测、下载及无印对照。
- 公开模型内的 64 组比特供课程实验使用。检测结果表示与选定水印匹配，无法凭它认定说话人身份或断言音频一定由 AI 生成。长语音取多窗口最高分，误报风险可能随窗口数增大。
- 噪声与混响采用模拟信号，未覆盖原论文全部变换、神经重建和主观听测。请勿把本组指标直接当作论文原始结果。
- 服务仅在启动器进程运行时可用，采用串行推理，建议使用短语音。取消前端等待后服务端可能继续计算。当前接口允许跨域，未配置鉴权，请勿直接对公网开放。

## 9. 附加文档

- [华为云运行与检查步骤](docs/华为云运行说明.md) · [权重加载和实际推理检查](scripts/verify_maskmark.py)

- [算法代码、华为云环境、训练与评测说明](algorithms/group_a073_maskmark/README.md)
- [方法配置](public/methods/group_a073_maskmark.json) · [样例目录](public/samples/group_a073_maskmark/)
- [平台原始 README](docs/平台原始README.md) · [使用说明](docs/使用说明.md) · [算法接入规范](docs/算法接入规范.md)
- [算法提交指南](docs/算法提交指南.md) · [小组 README 模板](docs/小组README模板.md) · [接入自查清单](docs/接入自查清单.md)
