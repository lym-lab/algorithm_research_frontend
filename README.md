# 音频水印的真实翻录实验（DeAR 复现与 AudioMarkNet 扩展）

**语音识别与合成课程大作业（A054 组）**　张嘉铭（[Apical-7280](https://github.com/Apical-7280)）

[在线体验 DeAR](https://159.138.159.250/#/methods/a054_dear)　[在线体验 AudioMarkNet](https://159.138.159.250/#/methods/a014_audiomarknet)　[本地运行](#本地运行)　[部署与复测](algorithms/DEPLOY.md)

一段带水印的音频经手机外放、麦克风重录后，还能读回多少位？主项目 **A054** 根据 DeAR 论文实现了 100 位音频水印系统，重点研究播放与录音之间的时间偏移，以及滤波对水印恢复的影响。补充项目 **A014** 则固定输入语音，比较 AudioMarkNet 作者模型与本组融合扩频方案对同一注册码的识别结果。

张嘉铭负责论文复现、模型训练、翻录实验、结果分析、课程平台接入与华为云部署。两个方法共用一台华为云 ECS，在[课程平台](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7)中分别展示。仓库提供推理代码、公开样例和实验记录，完整训练流程与原始麦克风录音保留在本地。

## 在线体验

打开 A054 页面后，直接点击「用样例试一试」即可加载合成旋律。A014 提供三个样例，先选中其中一个，再点击「用样例试一试」。加载完成后，调整参数并点击「开始处理」。页面会显示本次推理的结果图，并提供 JSON 报告下载。执行嵌入操作时，还可以试听和下载带水印的 WAV 文件。

| 想验证的问题 | 操作 | 参考结果 |
| --- | --- | --- |
| 写入水印后，白噪声会造成多少误码？ | A054 加载合成旋律后，将附加信道改为「20 dB 白噪声」 | 直接读回 100/100 位，加噪后读回 98/100 位 |
| 同一段语音换用两种方法，结果有何差异？ | A014 选择第二个样例（连续元音），加载后改为「作者与融合版对照」，保留 `p238` | 作者版命中 0/4 段，融合版命中 4/4 段 |
| 给语音加入停顿，作者模型的结果会怎样变化？ | A014 选择第一个样例（有停顿的元音），使用原样例参数 | 作者版命中 4/4 段 |

2026 年 12 月 20 日，两种方法均通过公网 HTTPS 推理、浏览器播放与结果下载测试，并在手机移动网络下完成访问验证。在线演示面向课程验收，两个方法共用一个推理进程。服务一次处理一个请求，忙时返回 HTTP 503。取消浏览器请求后，服务端已开始的推理仍可能继续执行。

上传的音频仅用于本次处理，解析时产生的临时文件会在请求结束时关闭。结果保存在进程内存中，下载链接最长有效 15 分钟，缓存达到 128 MiB 或服务重启时可能提前失效。分享实验时请使用上方的方法页链接。

## A054 真实翻录实验

### 从数字音频到实体录音

[Liu 等人的 DeAR 论文](https://arxiv.org/abs/2212.02339)（AAAI 2023）将水印嵌入小波域低频系数，在训练中模拟混响、带宽限制与噪声。由于缺少作者代码和权重，本组依据论文实现了[小波变换](algorithms/a054_dear/dwt.py)、[水印编码](algorithms/a054_dear/encoder.py)、[失真模拟](algorithms/a054_dear/distortion.py)和[解码](algorithms/a054_dear/decoder.py)。本组 v17 使用交织扩频码本和分阶段训练，网络结构、训练配置与论文存在差异。

真实翻录中，即使对齐了起点，播放和录音的采样位置仍可能逐渐错开。为此，[冻结版本 v17-ar1](algorithms/evidence/freeze.json) 使用实际播放的带水印文件作为参考，分段估计时延并校正录音的时间轴。解码器分别处理原频带和 1–3 kHz 带通信号，选择逐位软输出绝对值均值较高的一路，最后才与预设水印比对。该流程需要已知播放源，适用于能够取得对应文件的翻录实验。

### 实录结果

实验使用手机播放中文合成语音《旅途》和原创器乐《雨后》，用 USB 麦克风分别在 5 cm 和 20 cm 处录音。每种素材在每个距离下各有 3 条有效录音，共 12 条。每条水印包含 100 位，其中 8 位为固定同步字。

| 解码方式 | 正确位数 | 逐位准确率 | 100 位全部正确的录音数 |
| --- | ---: | ---: | ---: |
| 采集时使用固定带通 | 1,165 / 1,200 | 97.08% | 1 / 12 |
| 采集后使用自动选频复算 | 1,199 / 1,200 | 99.92% | 11 / 12 |

对同一批录音进行复算后，自动选频比固定带通多恢复了 34 位，整串读对的录音从 1 条增加到 11 条。12 条录音均选中了原频带，与直接保留原频带的解码结果一致。[逐条记录](algorithms/evidence/field_v17.json)列出了各次实验的录音距离、匹配位数和选频结果。

[数字失真实验](algorithms/evidence/table3_v17_n100.csv)采用另一批音频。v17 在 13 种常规数字失真下的平均逐位准确率为 99.49%。另外单独测试的混响、带通和噪声组合为 98.73%，1.1 倍变速时降至 50.14%。这两项均未计入上述平均值。

### 用自己的设备复测

下载带水印的[语音《旅途》](public/samples/a054_dear/field/A054-speech-v17.wav)或[音乐《雨后》](public/samples/a054_dear/field/A054-music-v17.wav)，用手机外放一次，并用另一台设备录下完整的 11.34 秒播放内容。上传录音后，在操作菜单中选择与播放素材对应的《旅途》或《雨后》实录分析，将附加信道设为「原样」。系统会从[播放文件清单](public/samples/a054_dear/field/manifest.json)读取对应的水印文本。

逐位图分别展示固定带通和原频带的读回结果，JSON 报告中的 `selected` 表示系统最终选用的频带。若[同步模块](algorithms/a054_dear/phase_sync.py)未能定位完整的播放片段，请核对素材名称和录音起止时间。

## A014 语音水印对照实验

选题初期，本组按闭源论文准备 AudioMarkNet 复现。经助教确认，作者已公开代码，因此保留已完成的复现与优化工作，将其作为补充项目。实验依据 [Zong 等人的 AudioMarkNet 论文](https://www.usenix.org/conference/usenixsecurity25/presentation/zong)（USENIX Security 2025），使用[作者发布包](https://zenodo.org/records/14722182)中的第 169 轮权重和三个推理所需的源码文件。

[作者版](algorithms/a014_audiomarknet/__init__.py)逐秒读取 16 位水印，全部位与目标注册码一致时记为命中。[融合扩频版](algorithms/a014_audiomarknet/fusion.py)利用自训练解码器的特征构建 11 个注册模板，通过时延搜索和置信度阈值识别目标。两种方案共用注册码名称，各自使用对应的编码和检测流程。

| 合成语音与模型 | 目标命中 | 嵌入信噪比 | 可复核文件 |
| --- | ---: | ---: | --- |
| 连续元音，作者版 | 0 / 4 | 42.22 dB | [输入](public/samples/a014_audiomarknet/source.wav)　[输出](public/samples/a014_audiomarknet/release.wav)　[报告](public/samples/a014_audiomarknet/release.json) |
| 连续元音，融合版 | 4 / 4 | 39.00 dB | [输入](public/samples/a014_audiomarknet/source.wav)　[输出](public/samples/a014_audiomarknet/quiet.wav)　[报告](public/samples/a014_audiomarknet/quiet.json) |
| 有停顿的元音，作者版 | 4 / 4 | 38.95 dB | [输入](public/samples/a014_audiomarknet/pauses.wav)　[输出](public/samples/a014_audiomarknet/paused_release.wav)　[报告](public/samples/a014_audiomarknet/paused_release.json) |

三组样例均使用注册码 `p238`，每秒检测一次。对同一段连续元音，融合版命中全部 4 段，嵌入信噪比较作者版降低 3.22 dB。将每秒后半段静音后，作者版也能在 4 个片段中全部读回目标码。

在 [VCTK 对照实验](algorithms/evidence/a014.json)中，按说话人拼接语音后共得到 14,686 个检测片段。作者版命中 14,656 段，融合版命中 14,685 段。

## 输入、参数与输出

[推理服务](algorithms/server.py)通过 `POST /process` 接收 `multipart/form-data` 表单，字段为 `method_id`、`audio` 和 JSON 字符串 `parameters`。每次上传一个单声道或双声道 WAV 或 FLAC 文件，时长 1–30 秒，采样率 8–96 kHz，文件不超过 12 MiB。服务在读取时将双声道混为单声道。

| 方法 | 参数 | 页面默认值 | 可选值与用途 |
| --- | --- | --- | --- |
| [A054](public/methods/a054_dear.json) | `operation` | `embed` | `embed` 嵌入并读回，`extract` 直接提取，`field_speech` 和 `field_music` 分析对应的外放录音 |
| A054 | `payload` | `A054-DeAR` | 嵌入文本为 1–11 个 UTF-8 字节。直接提取时留空可读取比特，实录模式使用预设文本 |
| A054 | `channel` | `clean` | `noise` 添加 20 dB 白噪声，`echo` 添加延迟 50 ms、幅度为原信号 0.3 倍的回声。提取和实录使用 `clean` |
| [A014](public/methods/a014_audiomarknet.json) | `operation` | `embed` | `embed` 嵌入并检测，`detect` 只检测已有标记 |
| A014 | `model` | `compare` | `compare` 同时运行作者版和音质优先版，`release` 为作者版，`quiet` 与 `strong` 分别侧重音质和抗噪 |
| A014 | `code` | `p238` | 从 11 个注册码中选择目标。检测时该参数用于统计命中，模型仍可返回其他注册码 |

A054 在 44.1 kHz 下处理音频，嵌入后按输入采样率导出 PCM16 WAV。直接提取时，留空目标文本可查看解码比特，填写文本后还可查看逐位匹配结果与误码率。公开[合成旋律](public/samples/a054_dear/source.wav)的[嵌入结果](public/samples/a054_dear/marked.wav)在默认参数下读对 100 位，[报告](public/samples/a054_dear/marked.json)记录的信噪比为 31.11 dB。另测一段 4 秒扫频音时，写入 `X12` 后读对 65 位，加入回声后读对 59 位。

A014 导出 16 kHz 浮点 WAV，按秒检测，末段不足一秒时补零。报告区分目标命中、其他注册码和未匹配三种情况。两种方法均用预处理后的输入与实际导出音频计算信噪比。

## 本地运行

以下命令适用于 Windows PowerShell，在仓库根目录执行。建议使用 Python 3.12 和 Node.js 24，Python 依赖列在 [requirements.txt](algorithms/requirements.txt) 中。模型在 CPU 上运行，无需 CUDA。若只想查看实验结果，可直接使用在线演示和上方的静态样例。

### 1. 安装依赖

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchaudio==2.11.0
.\.venv\Scripts\python.exe -m pip install -r algorithms/requirements.txt
npm.cmd install --no-package-lock
```

### 2. 导入权重

从百度网盘下载所需的权重包。只运行 A054 时，下载第一行的文件即可。

| 项目 | 权重文件 | 提取码 |
| --- | --- | --- |
| A054 DeAR | [A054-weights.zip](https://pan.baidu.com/s/1_kM3WFYYFVGXWFCOhX3rkw) | `A054` |
| A014 AudioMarkNet | [A014-weights.zip](https://pan.baidu.com/s/1P3ayZ7UoAEJs-LUFt0JmIg) | `A014` |

运行 A014 作者模型还需要从 [Zenodo](https://zenodo.org/records/14722182) 下载 `AudioMarkNet_artifacts.zip`，导入程序会从中提取三个源码文件。将压缩包放在仓库根目录，无需手动解压。以下命令同时导入两个项目。

```powershell
.\.venv\Scripts\python.exe algorithms/import_models.py A054-weights.zip A014-weights.zip AudioMarkNet_artifacts.zip
```

[导入程序](algorithms/import_models.py)按[校验清单](algorithms/checksums.json)核对每个文件，再写入 `algorithms/models/`。完整导入应输出六条 `OK`，对应三个权重文件和三个作者源码文件。只运行 A054 时，命令中仅保留第一个压缩包即可。

### 3. 构建并启动

```powershell
npm.cmd test
npm.cmd run build
.\.venv\Scripts\python.exe -B algorithms/server.py --only both
```

在浏览器打开 [A054 本地页面](http://127.0.0.1:8765/#/methods/a054_dear)或 [A014 本地页面](http://127.0.0.1:8765/#/methods/a014_audiomarknet)。只运行一种方法时，将 `both` 改为 `a054` 或 `a014`。本地 Python 服务同时提供构建后的页面与推理接口，云端服务则通过 `--public-base` 将运行时配置指向同站 HTTPS 接口。

### 4. 复测

保持服务运行，在另一窗口执行 `node scripts/verify_watermarks.mjs`。[接口测试](scripts/verify_watermarks.mjs)会提交公开样例，下载返回文件并核对报告。[配置测试](tests/watermarks.test.js)则检查样例参数、参考音频与冻结文件的校验值。[样例生成脚本](algorithms/make_samples.py)只处理数字样例。导入全部模型后运行 `.\.venv\Scripts\python.exe algorithms/make_samples.py` 会覆盖这些样例，保留两份外放参考文件。

[华为云部署与复测](algorithms/DEPLOY.md)　[课程接入规范](docs/算法接入规范.md)　[接入自查清单](docs/接入自查清单.md)

课程平台、论文作者发布的代码和模型及各项依赖沿用各自的许可条件。仓库不包含作者发布包、模型权重、训练语料或私人录音。
