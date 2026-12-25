# A120 · 异步语音匿名化：人耳听着像本人，机器还认得出吗？

**吴孟晨**（[XiaoWuMengchen](https://github.com/XiaoWuMengchen)）｜单人完成论文复现、评测、数值故障定位与修复、云端运行及平台接入。
课程组号：**A120**，非开源音频隐私保护方向。方法 ID：`a120_voice`，提交分支：`a120_submission`。

将一段人声分解为内容、韵律与说话人特征，修改 256 维说话人向量的一部分，再用原生成器合成语音。目标是让说话人验证系统更难确认身份，同时保留词句和人耳熟悉的声音。点击下方样例可以直接听。处理自己的录音需要启动推理服务。

| 生成器 | 输入 | 实验输出 | 准确复用样例参数 |
| --- | --- | --- | --- |
| Diff-HierVC | [原声](public/samples/a120_voice/original.wav) | [修改后](public/samples/a120_voice/diffhiervc_170.wav) | 次子空间 170，音高限制关 |
| FACodec | [原声](public/samples/a120_voice/original.wav) | [修改后](public/samples/a120_voice/facodec_45.wav) | 次子空间 45，音高限制关 |

两份样例均取自先导实验，内容为 *Then the mother lifted up her voice and wept.*。先辨别词句，再比较音色。工作台还会用完整身份向量生成重合成对照，便于分辨生成器自身造成的音色变化。

## 运行

### 已配置好的答辩电脑

双击 [start.bat](start.bat)，保持运行窗口打开。页面自动打开后点「用样例试一试」或上传文件，再点「开始处理」。先听重合成，再听修改版，同一句话里比较音色。第一次使用各模型时会加载权重，之后可以连续处理。若页面没有自动打开，点击 [本机页面](http://127.0.0.1:8120/#/methods/a120_voice)。

### 在另一台电脑安装

准备 Python 3.10–3.12、Node.js 22+，建议使用 NVIDIA GPU。Windows 实测 Python 3.12、PyTorch / torchaudio 2.5.1+cu121、RTX 4060 Laptop，前端 Node.js 24。以下命令均在仓库根目录执行。

**模型下载：** [百度网盘](https://pan.baidu.com/s/1lYChEElgo_4CiMB_ej8t9Q)（提取码：`2wtk`，永久有效）。独立包 `A120_models.zip`（2.38 GB，共 43 个文件）包含两套推理权重、配套模型代码和先导演示空间。压缩包 SHA-256：`7e4c3b85acd5978084c30a7fd3b76303b7d72cfac5996cb71bc4f5a986910594`。

1. 将压缩包中的 `assets/` 整个解压到 [算法目录](algorithms/a120_voice/)，例如应能找到 `algorithms/a120_voice/assets/facodec/speaker_space.npz`。`assets/` 下有 `diffhiervc/`、`xls-r-300m/`、`facodec/`、`Diff-HierVC/`、`facodec_space/`。两套模型各有一份专属的 `speaker_space.npz`，不可互换。所有相对路径与 SHA-256 见 [校验清单](algorithms/a120_voice/checksums.json)。
2. 创建虚拟环境并装依赖。以 Windows PowerShell、CUDA 12.1 为例：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.venv\Scripts\python.exe -m pip install -r algorithms/a120_voice/requirements.txt
.venv\Scripts\python.exe algorithms/a120_voice/assets_path.py
npm install
npm run build
.\start.bat
```

校验脚本应显示 `facodec 15 files OK` 和 `diffhiervc 28 files OK`。Linux 下将 Python 路径换为 `.venv/bin/python`，按驱动选择配套的 torch 和 torchaudio，最后用 `.venv/bin/python algorithms/a120_voice/server.py` 代替 `start.bat`。

3. 可选的开发模式：如果已用上述方式启动服务，直接跳到第 4 步。开发调试时，先激活虚拟环境，执行下方命令，再在另一个终端执行 `npm run dev`，打开 [开发页面](http://127.0.0.1:5173/#/methods/a120_voice)。

```bash
python algorithms/a120_voice/server.py
```

4. 选择一段清晰的单人声音，初次试用建议保留默认参数。处理完成后可试听并下载两段 WAV、三行波形对照图和本次参数记录。也可在已激活的 Python 环境中直接运行：

```bash
python algorithms/a120_voice/infer.py public/samples/a120_voice/original.wav output.wav --model diffhiervc --dimensions 170 --no-clip
python algorithms/a120_voice/infer.py public/samples/a120_voice/original.wav output_fac.wav --model facodec --dimensions 45
```

## 接口与参数

[方法配置](public/methods/a120_voice.json) 已加入 [公共索引](public/methods/index.json)。[推理服务](algorithms/a120_voice/server.py) 接收 `POST http://127.0.0.1:8120/process`，类型为 `multipart/form-data`，字段为 `method_id=a120_voice`、`audio` 和 JSON 字符串 `parameters`。例如 `{"model":"diffhiervc","space":"secondary","dimensions":170,"clip_pitch":true}`。

| 字段 | 含义与约束 |
| --- | --- |
| `audio` | 一段 WAV / FLAC，1–15 秒，最多 12 MB，8–96 kHz，单声道或立体声。服务统一转换为 16 kHz 单声道。 |
| `model` | `diffhiervc`（默认）或 `facodec`。 |
| `space` | `secondary` 次子空间，从第 218 或 200 个方向向前取；`primary` 主子空间，从第 1 个向后取；`residual` 残差，从第 256 个向前取。 |
| `dimensions` | 整数，可省略。次子空间 0–200，默认 Diff-HierVC 170、FACodec 45；主 / 残差 0–80，默认分别为 20 / 5。0 表示重合成。 |
| `clip_pitch` | 布尔值，默认开启，只作用于 Diff-HierVC。限制异常预测基频，保留无声帧。两次扩散使用相同随机种子 1054575262。 |

服务仅监听本机， [状态检查](http://127.0.0.1:8120/health) 显示资源是否齐全，首次加载再核对文件哈希。单进程每次处理一段，忙时返回 429。网页取消等待后已开始的计算会继续；上传内容不长期保存，结果仅保留在内存，最多 10 分钟或最近 12 批，先到为准。运行时无需外网。云端使用同一服务通过本机端口转发访问，不提供常驻公网接口。

## 实现与实验

复用两种冻结的生成器，独立实现[协方差特征分解、投影与置零](algorithms/a120_voice/subspace.py)及[两套推理路径](algorithms/a120_voice/infer.py)。FACodec 在解码前替换音色向量；Diff-HierVC 在音高预测和频谱生成前修改说话人条件。原声和重合成之间反映合成损失，重合成和修改版之间反映移除方向的影响。

| 完整开发集代表点 | WER：重合成 → 修改后 | ECAPA EER：重合成 → 修改后 | EER 增幅（百分点） |
| --- | ---: | ---: | ---: |
| FACodec，次子空间 45 | 2.4636% → 2.4599% | 2.82% → 2.89% | +0.07 |
| Diff-HierVC，次子空间 170 | 3.0530% → 3.1096% | 4.91% → 7.64% | +2.73 |

完整 dev-clean 共 2,703 句，每个条件 28,710 对声纹验证试验。Diff-HierVC 的 EER 增加 2.73 个百分点，接近原文的 2.43；FACodec 增加 0.07 个百分点，低于原文的 3.97。复现使用 SpeechBrain ECAPA，与原文 ASVSubtools 权重不同。在线演示使用先导实验的两套投影空间，表中完整开发集代表点另用 8,192 句估计方向。高强度处理会损失内容，结果不保证隐藏每位说话人的身份。

**FACodec 残差码对照。** 网页保留全部编码。固定用 104,014 句估计投影方向，移除 45 个次子空间方向时，保留全部码的 ECAPA EER 从 2.82% 升至 2.91%；离线只保留韵律和内容码（pc）时，从 4.90% 升至 6.32%。pc 的 WER 在固定 12 句上均为 1.78%。[完整集声纹对照](algorithms/a120_voice/results/full_dev_key_summary.csv) · [Figure 3 扫描数据](algorithms/a120_voice/results/figure3.csv)（声纹用 189 句，转写用 12 句）。

**真人听测。** FACodec（保留全部码，次子空间 45）和 Diff-HierVC（次子空间 170）各 12 对，每对 5 票，至少 3 票选同一人即通过。两组各有 50/60 票选同一人，按语音对统计均为 12/12。[逐对票数](algorithms/a120_voice/results/listening.csv)

**改进：解决残差组生成失败。** 对 6 句话固定随机种子，分别移除 20、40、80 个残差方向。异常音高进入 Mel 先验后，原始推理在 18 种组合中出现 8 次无效频谱。只将非零预测基频限制在 20–1,000 Hz 后，失败降至 0 次。华为云 T4 进一步完成 189 句 × 3 组，共 567 次有效生成。

- [完整开发集客观结果](algorithms/a120_voice/results/full_summary.csv) · [基频修复后评分](algorithms/a120_voice/results/residual_pitch_summary.csv)
- [实测波形图](algorithms/a120_voice/results/waveform.png) · [运行依赖](algorithms/a120_voice/requirements.txt) · [资源定位与校验](algorithms/a120_voice/assets_path.py) · [平台接口测试](tests/a120.test.js)

## 本机与华为云实测

**本机 RTX 4060 Laptop。** `npm run build` 构建成功。启动服务后在 PowerShell 设置 `$env:A120_LIVE='both'` 再执行 `npm test`，8 项测试全部通过。测试截取样例前两秒作为新输入，调用平台的处理函数，分别用两套模型生成并下载音频和图片。普通 `npm test` 会跳过需要运行服务的测试。

**华为云 ECS。** 2026-12-20 在 Tesla T4 上部署网页与推理服务（FP32，Python 3.10.12，PyTorch / torchaudio 2.8.0+cu128，transformers 4.46.3）。通过端口转发，使用课程前端的请求函数处理另一段男声（LibriSpeech dev-clean 6295-64301-0009，16 kHz，3.005 秒）。三次各取回重合成 WAV、修改版 WAV 和波形 PNG，全部 9 个文件通过检查。详见 [参数、耗时与文件校验记录](algorithms/a120_voice/results/cloud_test.json)。

| 生成器与设置 | 音高限幅 | 请求时模型状态 | 请求耗时 |
| --- | --- | --- | ---: |
| Diff-HierVC，次子空间 170 | 开 | 首次加载 | 15.939 秒 |
| FACodec，次子空间 45 | 不适用 | 首次加载 | 3.792 秒 |
| Diff-HierVC，残差子空间 20 | 开 | 已加载 | 1.537 秒 |

耗时从提交请求计到收到结果清单，包含网络往返，另行下载文件的时间未计入。首次和已加载的两次 Diff-HierVC 请求使用了不同参数。测试结束后云端服务已停止，本机演示无需连接云端。

## 来源与署名

- Rui Wang 等，APSIPA ASC 2025，[Investigation of Perception Inconsistency in Speaker Embedding for Asynchronous Voice Anonymization](https://arxiv.org/abs/2510.05718)。
- [FACodec v1 模型](https://huggingface.co/amphion/naturalspeech3_facodec/tree/314afc3ea1455ba881a0e484ef9408b6cb996736) · [对应模型代码](https://huggingface.co/spaces/amphion/naturalspeech3_facodec/tree/c592f44748dc6fd633b309631ea81eb36295a2e9/Amphion/models/ns3_codec)。
- [Diff-HierVC 源码及配套 BigVGAN](https://github.com/hayeong0/Diff-HierVC/tree/3ed2253cbe5bdd13f3934eae7e40ab5102ab2bde) · [官方权重](https://drive.google.com/drive/folders/1THkeyDlA7EbZxwnuuxGsUOftV70Fb7h4) · [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m/tree/1a640f32ac3e39899438a2931f9924c02f080a54)。第三方模型与代码沿用各自上游许可及使用条件。
- 样例原声来自 V. Panayotov 等的 [LibriSpeech ASR corpus](https://www.openslr.org/12/)，dev-clean，1993-147149-0011，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原声转为 WAV，两个示例输出为本组修改说话人向量后重新合成的版本。
- [课程统一前端](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7) · [平台使用说明](docs/使用说明.md) · [接入规范](docs/算法接入规范.md)。
