# 第A104组 · SpeechGuard 可恢复、可定制的语音隐私保护

本项目复现了 SpeechGuard 的声纹变换、敏感词定位和按权限恢复。以一段 3.105 秒的英语录音为例，公开版改变音色并将两个敏感词所在区间静音，合作者版恢复音色但保留静音，管理员版尝试恢复完整语音。扩展实验考察了压缩、加噪和重采样对恢复效果的影响。

[试听原声](public/samples/speechguard/input.wav) · [公开版](public/samples/speechguard/public.mp3) · [合作者版](public/samples/speechguard/collab.wav) · [管理员版](public/samples/speechguard/admin.wav) · [实验主表](algorithms/speechguard/experiments/results/main_table.md) · [运行指南](#run) · [代码与文档](#files)

## 1. 小组与项目

| 项目 | 信息 |
|---|---|
| 正式选题 | SpeechGuard: Recoverable and Customizable Speech Privacy Protection（可恢复、可定制的语音隐私保护系统） |
| 王羿博 [@114BiT514](https://github.com/114BiT514) | 复现预处理、频域扭曲、内容检测与加密、权限分发模块，完成三个数据集的实验评估。 |
| 韩旭彤 [@HanaShirosaki09](https://github.com/HanaShirosaki09) | 开发 Gradio 双角色前端，完成华为云昇腾部署，主导信道鲁棒性研究并改进完整性标签。 |
| 方法 ID | [`speechguard`](public/methods/speechguard.json) |
| 本组 Fork | [HanaShirosaki09/algorithm_research_frontend](https://github.com/HanaShirosaki09/algorithm_research_frontend) |
| 提交分支 | [`speechguard_submission`](https://github.com/HanaShirosaki09/algorithm_research_frontend/tree/speechguard_submission) |

**快速看结果**　打开下图，沿同一时间轴比较六条音轨。样例中 **POLITICS** 和 **RELIGION** 的定位区间分别为 1.64–2.04 秒和 2.20–3.10 秒。按帧对齐、两侧留出余量并合并后，实际保护区间为 **1.332–3.105 秒**。请重点听最后约 1.8 秒，比较哪条音轨保留音色，哪条保留原话。[查看区间报告](public/samples/speechguard/report.json)

![同一段英文语音的原声、变声、加密试听、公开静音、合作者与管理员频谱](public/samples/speechguard/spectra.png)

## 2. 论文与代码来源

- **原论文**　Jingmiao Zhang, Suyuan Liu, Jiahui Hou, Zhiqiang Wang, Haikuo Yu, Xiang-Yang Li. [SpeechGuard: Recoverable and Customizable Speech Privacy Protection](https://www.usenix.org/conference/usenixsecurity25/presentation/zhang-jingmiao). USENIX Security 2025. [论文全文](https://www.usenix.org/system/files/usenixsecurity25-zhang-jingmiao.pdf)
- **复现与基线**　本组的[算法实现](algorithms/speechguard/src/)与课程平台一同提交。比较方法包括[单参数扭曲、McAdams 和 Overo](algorithms/speechguard/src/baselines/methods.py)以及 [VoiceMask](algorithms/speechguard/src/baselines/voicemask.py)。对照实现以本分支源码为准，论文数值单列。
- **平台来源**　基于课程仓库 [algorithm_research_frontend · bc0f399](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7) 接入，保留独立 Gradio 页面。平台负责演示与请求调度，两个入口共用算法和模型。
- **第三方资源**　模型来源与版本见[权重清单](algorithms/speechguard/src/models.py)，软件依赖见[环境文件](algorithms/speechguard/environment.yml)。第三方代码、预训练权重和数据集按各自的许可证及使用条款使用。仓库不附带模型权重、完整语料库或志愿者录音。

## 3. 本组实现与验证

| 工作 | 实现与完成情况 | 如何核对 |
|---|---|---|
| 论文复现 · 声纹保护 | 对语音分帧、检测语音活动并分段，按段生成频率映射。授权方用保存的参数进行逆变换 | [频谱扭曲](algorithms/speechguard/src/acoustic/warping.py) · [映射测试](algorithms/speechguard/tests/test_warping.py) |
| 论文复现 · 内容定位 | Wav2Vec2 给出英文单词和时间，合并词表、正则与 BERT 实体识别的命中。支持人工增删 | [定位与检测](algorithms/speechguard/src/content/detect.py) · [样例报告](public/samples/speechguard/report.json) |
| 论文复现 · 内容保护 | 对敏感片段执行 AES-CTR 加密，分别实现 PCM 片段处理和 MP3 帧体处理 | [PCM](algorithms/speechguard/src/content/encrypt.py) · [MP3](algorithms/speechguard/src/content/mp3_crypto.py) |
| 论文复现 · 按权限恢复 | 分别控制音色和内容的恢复权限，生成三种角色的试听结果 | [授权模块](algorithms/speechguard/src/auth/) · [端到端流程](algorithms/speechguard/src/pipeline.py) |
| 扩展实验 · 信道鲁棒性 | 扫描码率、噪声与带宽，比较受损后直接解密和校验失败静音。已完成离线评估 | [信道扫描](algorithms/speechguard/experiments/exp9_channel_sweep.py) · [完整性实验](algorithms/speechguard/experiments/exp11_mac_integrity.py) |
| 平台适配 | 已接入录音、上传、手动区间、六轨试听、频谱和角色切换。Gradio 支持词级编辑与重新发布 | [统一平台](src/components/SpeechGuard.jsx) · [HTTP 服务](algorithms/speechguard/server.py) · [Gradio](algorithms/speechguard/app/main.py) |

## 4. 复现结果与论文对照

### 4.1 保护与恢复前后的声纹验证错误率和词错误率

表中每格依次为 **EER / WER**，单位均为 %。EER 是说话人验证等错误率，在这里升高意味着验证器更难匹配身份。WER 是词错误率，越低表示识别出的文本越接近参考文本。授权恢复后，两个指标都应与原始语音对照。

| 数据集 | 本组原始 | 本组保护 | 本组恢复 | 论文保护 |
|---|---:|---:|---:|---:|
| LibriSpeech test-clean | 1.61 / 2.08 | 40.01 / 5.44 | 2.95 / 2.23 | 34.50 / 4.80 |
| VCTK | 1.22 / 3.53 | 39.27 / 10.09 | 2.58 / 4.74 | 35.66 / 14.81 |
| 志愿者录音 | 0.39 / 18.23 | 35.10 / 33.56 | 2.16 / 21.06 | 30.29 / 10.97 |

在 test-clean 上，保护后 EER 上升 **38.40 个百分点**，WER 同时上升 **3.36 个百分点**。授权恢复后 WER 与原始值相差 0.15 个百分点。志愿者录音的原始 WER 已达 18.23%，保护后又上升 15.33 个百分点，说明标准朗读语料上的可懂度结果不能直接外推到现场录音。

**比较范围**　本组 VCTK 使用 108 人、8,100 句，WER 取其中 200 句。志愿者按主表记录为 11 人、660 句，WER 抽取 330 句，论文为 18 人、1,300 句。说话人构成、采样和评测模型会影响绝对数值。结果来自本组复现实验，平台联调时未重新跑全量评测。

[主表及攻击条件](algorithms/speechguard/experiments/results/main_table.md) · [分组结果与协议](algorithms/speechguard/experiments/results/main_table.json) · [声纹评测](algorithms/speechguard/experiments/eval_asv.py) · [转写评测](algorithms/speechguard/experiments/eval_asr.py)

### 4.2 不同发布方式下的目标词识别结果

[MP3 实验](algorithms/speechguard/experiments/results/fnr_eval_mp3.json)在同一批 25 句语音上追踪 62 个目标词，使用 Conformer、束宽 4 评测 128 kbps MP3。这里的 FNR 指目标词在评测转写中未被识别出的比例。

| 发布条件 | 识别出的目标词 | FNR |
|---|---:|---:|
| 常规 MP3 | 56 / 62 | 9.68% |
| 帧体加密 | 0 / 62 | 100.00% |
| 静音替换 | 1 / 62 | 98.39% |

常规 MP3 已有 6 个目标词未被识别。加密版的 0 / 62 仅描述该识别器在本次样本上的表现，不能证明自动检测覆盖了所有敏感词，也不能保证其他识别器或听众无法辨认。[评测脚本](algorithms/speechguard/experiments/eval_fnr_mp3.py)

### 4.3 扩展实验：信道失真对授权恢复的影响

对 120 个目标词，在接收方有权限的条件下，比较直接解密与逐段校验两种策略。表中是整句转写中仍能识别的目标词数。

| 传输条件 | 直接解密 | 校验失败则静音 |
|---|---:|---:|
| 无附加噪声 | 109 | 109 |
| 信噪比 20 dB | 14 | 2 |
| 信噪比 10 dB | 3 | 0 |

无附加噪声时，两种策略得到相同计数。加噪后，静音策略会舍弃无法通过校验的片段，代价是授权用户也听不到这些内容。整句中可能还有同名词，因此需结合区间定位判断残留词来自何处。[实验 11 数据](algorithms/speechguard/experiments/results/exp11_mac_integrity.json) · [实验 13 定位分析](algorithms/speechguard/experiments/results/exp13_integrity.json) · [完整信道曲线](algorithms/speechguard/experiments/results/fig_exp9_curves.png)

**两种静音的用途不同。** [论文第 4.3 节](https://www.usenix.org/system/files/usenixsecurity25-zhang-jingmiao.pdf#page=9)中的静音帧用于无权限听众。本组扩展针对有权限但数据受损的情况，比较每段明文 SHA-256 摘要的前四字节，校验失败才静音。这一策略仅用于离线实验。无密钥短摘要无法提供抗恶意篡改的认证保证。

## 5. 样例与试听

| 样例 | 输入与参数 | 输出与观察重点 |
|---|---|---|
| 声纹保护 | [原始 WAV](public/samples/speechguard/input.wav) · `voice`、`standard`、`demo=true` | [标准档 WAV](public/samples/speechguard/output.wav)，比较音色和词句 |
| 分角色发布 | 同一录音 · `lab`、`standard`、`demo=true`，不加手动区间 | [公开版](public/samples/speechguard/public.mp3) · [合作者](public/samples/speechguard/collab.wav) · [管理员](public/samples/speechguard/admin.wav)，比较音色和内容分别恢复到哪一步 |

| 音轨 | 使用场景 | 听到的内容 |
|---|---|---|
| 原始录音 | 录音者核对原话和时间点 | 原声与全部话语 |
| 仅变声 | 经同意公开谈话内容，但希望降低声纹可识别性 | 音色改变，词句仍在 |
| 加密屏蔽 | 需要保留授权恢复能力的受控分发演示 | 敏感段播放加密 PCM 样本，振幅降至 4.5% |
| 静音分发 | 对外发布、听众无内容权限 | 变声并静音，不直接播放密文 |
| 合作者 | 团队需要核对说话人的语气，无权查看敏感词 | 恢复音色，保护区间保持静音 |
| 管理员 | 授权人员核对原话 | 从保留的加密数据恢复音色和内容，逆变换有误差 |

[低音量试听 WAV](public/samples/speechguard/masked.wav) 和 [原始加密 MP3](public/samples/speechguard/encrypted.mp3) 来自同一次发布。前者只演示 PCM 密文的听感，后者使用 MP3 帧体加密，直接播放可能出现刺耳声音或解码错误。导出文件不含凭据。管理端使用内存中的密钥和参数恢复，不能从公开静音版恢复原话。没有敏感区间时不提供加密 MP3。

## 6. 输入、参数与输出

输入为一个非静音 WAV 文件。网页会填入默认参数。直接调用 HTTP 接口时，必须提供字符串 `mode`、`level` 和布尔值 `demo`，可选字符串 `ranges` 用于补充时间区间。表中默认值适用于上传文件。平台现场录音默认选择分角色演示。

| 字段 | 取值与用途 |
| --- | --- |
| audio | 单声道或双声道 WAV，8–96 kHz，0.25–15 秒，最大 10 MiB。双声道取均值，转换至 16 kHz。 |
| mode | voice（默认）返回音色变化的 WAV。full 调用转写、检测与发布流程，返回敏感区域静音的公开 MP3。lab 生成公开版、仅变声、加密试听、合作者和管理员音频，命中时额外返回加密 MP3，配合本地原音、六轨频谱及报告展示。合作者的加密区间静音，管理员使用密钥解密并逆变换。 |
| ranges | 可选，按秒补充保护区间，例如 0.3-0.6,1.8-2.1。仅 full 和 lab 支持。每侧扩展 8 帧，每帧 36 ms。 |
| level | light、standard（默认）、strong 对应扭曲距离 0.3–0.4、0.5–0.6、0.7–0.8。较强的扭曲可能影响辨词。 |
| demo | 默认 false。true 为频谱变换设置随机种子 42，仅用于样例对比。 |

平台向 `http://127.0.0.1:8769/process` 发送 multipart POST，包含 audio、method_id=speechguard 和 parameters JSON。一次只处理一个任务。取消网页等待不会中断后台计算。临时发布目录在处理结束时清理，结果仅保存在内存中，最多 32 次任务，10 分钟后过期。持链接者可访问结果，请仅用于本机演示。接口不返回授权密钥，也不提供事后恢复。

**直接请求示例**　先按第 7 节启动轻量或完整服务，再在仓库根目录使用 PowerShell 7 执行以下命令。返回值中的 `artifacts` 列出结果文件。

```powershell
$form = @{
    method_id = 'speechguard'
    audio = Get-Item './public/samples/speechguard/input.wav'
    parameters = '{"mode":"voice","level":"standard","demo":true}'
}
$result = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8769/process' -Form $form
$result.artifacts
```

服务地址由[方法配置](public/methods/speechguard.json)中的 `adapter.endpoint` 指定。更换端口时须同步调整服务监听地址。网页显示的保护比例为合并区间占总时长的比例，示例中的 57.1% 表示时间覆盖率。

<a id="run"></a>

## 7. 环境、安装与首次运行

| 目的 | 启动方式 | 所需资源 |
|---|---|---|
| 直接试听六轨、查看频谱与实验数据 | 只运行 7.1 的窗口二，进入方法页 | Node.js，无需模型 |
| 上传 WAV，验证声纹保护 | 运行 7.1 两个窗口 | CPU、轻量依赖 |
| 检测、屏蔽、发布和恢复 | 保留窗口二，用 7.2 替换窗口一 | Conda、FFmpeg、两套模型，支持 CPU 或 CUDA |

### 7.1 统一平台与轻量服务

准备 Python 3.10 或更高版本，Node.js 22 或更高的 LTS 版本。在仓库根目录打开两个 PowerShell 窗口。

**窗口一** 启动本地服务。声纹模式只需[轻量依赖](algorithms/speechguard/requirements-web.txt)。

```powershell
cd algorithms/speechguard
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
.\.venv\Scripts\python.exe server.py
```

**窗口二** 启动课程平台。

```powershell
npm.cmd install
npm.cmd run dev -- --port 5173 --strictPort
```

进入 [SpeechGuard 方法页](http://127.0.0.1:5173/#/methods/speechguard)，选择上面的原始 WAV，使用声纹保护、标准档，开启固定扭曲参数，点击“开始处理”。播放和下载结果，和标准档输出对比。样例为 16 kHz 单声道、3.105 秒。默认关闭固定参数，重复处理音色会变化。

### 7.2 完整服务与 Gradio

关闭轻量服务，从仓库根目录另开 PowerShell。第一条命令进入算法目录，后续命令均在该目录执行。已有完整环境可跳过创建步骤。[环境清单](algorithms/speechguard/environment.yml) · [算法依赖](algorithms/speechguard/requirements.txt)

~~~powershell
Set-Location algorithms/speechguard
conda env create -f environment.yml
conda activate speechguard
~~~

**配套提交物（共 4 项）**　[百度网盘下载「语音识别大作业」](https://pan.baidu.com/s/1Z5_6t63Y0uTJu4y7Wpwn6w?pwd=m39b)　提取码 `m39b`

两个模型权重包和两个语料包均为本组提交物。仅运行离线演示时，下载第一项即可。

| 文件 | 用途 | 使用方法 |
|---|---|---|
| `weights-hfcache.zip` | Wav2Vec2 和 BERT 推理权重 | 离线演示只需此包。放在 `algorithms/speechguard/` 下，运行下方导入命令。 |
| `weights-pretrained.zip` | 说话人验证和语音识别评测模型 | 解压到 `algorithms/speechguard/data/`，保留 `pretrained/` 目录。 |
| `librispeech.zip` | LibriSpeech 评测语料 | 解压到同一 data 目录，保留 `librispeech/LibriSpeech/` 层级。 |
| `self_recorded.zip` | 志愿者语音切片与评测清单，仅供获授权的实验使用 | 仅在获授权后解压到同一 data 目录，保留 `self_recorded/` 目录。请勿公开转发。 |

**任选一种方式准备模型。** 离线只需 weights-hfcache.zip，以下命令中的路径可替换。若已解压到 data/hf-cache/hub，直接执行后续校验。

~~~powershell
python prepare_models.py --archive ".\weights-hfcache.zip"
~~~

没有压缩包时，联网运行 `python prepare_models.py --download` 从 [Wav2Vec2](https://huggingface.co/facebook/wav2vec2-large-960h-lv60-self) 和 [BERT](https://huggingface.co/dbmdz/bert-large-cased-finetuned-conll03-english) 获取指定版本。若设置了 HF_HUB_OFFLINE，下载前先关闭。两种方式均依据[模型清单](algorithms/speechguard/src/models.py)校验权重 SHA-256。[导入器](algorithms/speechguard/prepare_models.py)优先读取 HF_HUB_CACHE，其次为 HF_HOME 下的 hub，默认使用算法目录 data/hf-cache/hub。演示不需要实验数据和评测模型。

~~~powershell
python prepare_models.py
python server.py --studio
~~~

等待[服务状态](http://127.0.0.1:8769/health)显示 full 和 studio 均为 true。两个入口共用模型和设备，推理串行执行。加载后点击“重新检查服务”。显存紧张可在启动前执行 `$env:SG_DEVICE='cpu'`。只运行统一平台时用 `python server.py`，首次完整请求时加载模型。

1. 在根目录启动前端，进入 SpeechGuard，点击“载入分角色样例”并开始处理。
2. 点击“进入高级演示”打开 [Gradio](http://127.0.0.1:7862/)。两个页面不自动传递录音。在“音频主人”页重新载入样例，执行保护和敏感检测，选择起始词和结束词，增删敏感项并发布。
3. 在听众页切换角色。公开听众无恢复凭据，合作者恢复音色，管理员还可恢复内容。编辑后需重新发布。角色选择仅供本机演示。
4. 英文转写和实体识别可能漏检或误判。中文请在统一平台手动指定区间。高级演示会将任务和凭据写入算法目录 data/probe/app 和本机临时缓存，演示后请按需清理，勿分享工作目录。

[Gradio 源码](algorithms/speechguard/app/main.py) · [授权实现](algorithms/speechguard/src/auth/) · [发布管线](algorithms/speechguard/src/pipeline.py)

完整模式可在 CPU 上运行，推理会占用较多内存。[设备选择逻辑](algorithms/speechguard/src/models.py)在自动选中 CUDA 但可用显存低于 3,500 MiB 时回退到 CPU。该阈值用于设备选择，未测定最低硬件配置。仅使用 Gradio 时无需启动前端，页面默认带入样例。

### 7.3 现场录音与人工复核

1. 用支持 AudioWorklet 的浏览器打开本机方法页，在 localhost、127.0.0.1 或 HTTPS 下授权麦克风。录制 0.25–15 秒，停止后可先试听。点击“开始处理”才会上传到本机服务。
2. 对照时间轴试听原声、公开听众和管理员音轨。若只听到变声，请先检查命中的区间。公开模式只返回公开版，分角色模式在同一请求中返回各角色音轨，适合本机对照。
3. 漏检或处理中文语音时，可在“输入素材”下方手动填写实际区间。例如录音超过 2 秒时输入 `1-2`，点击“屏蔽所选区间”，再试听公开版。重录后请重新核对区间。Gradio 还支持在转写结果上选择起止词并重新发布。

### 7.4 命令行演示与清理

如需绕过页面检查算法，在完整环境的 `algorithms/speechguard/` 目录执行以下命令。

```powershell
python -m src.pipeline demo assets/sample_utt.wav --outdir data/probe/pipeline
```

输出目录包含 `summary.json`、音频和恢复所需的本地材料。演示结束后在各窗口按 Ctrl+C 停止服务。确认无需保留结果后，可清理本次任务对应的 `data/probe/pipeline/`、`data/probe/app/` 子目录及 Gradio 临时音频。请勿将录音、凭据和模型缓存提交到仓库。

## 8. 实验复核与已知限制

### 如何复核数据

平台演示只需两套推理权重。完整评测另需 SpeechBrain ECAPA-TDNN、Conformer 等评测权重及相应语料。以下路径相对于 `algorithms/speechguard/`。仓库提供[实验脚本](algorithms/speechguard/experiments/)和[结果文件](algorithms/speechguard/experiments/results/)，复核已有数值无需下载语料。

| 任务 | 额外准备 | 脚本与记录 |
|---|---|---|
| 频率映射与参数选择 | [LibriSpeech](https://www.openslr.org/12/) dev-clean 放在 `data/librispeech/LibriSpeech/dev-clean/` | [参数扫描](algorithms/speechguard/experiments/exp1_dist_scan.py) · [结果曲线](algorithms/speechguard/experiments/results/fig_exp1_fig7.png) |
| 减小扭曲攻击仿真 | 无需语料 | [仿真脚本](algorithms/speechguard/experiments/exp2_reducing_attack.py) · [试验结果](algorithms/speechguard/experiments/results/exp2_reducing_attack.csv) |
| 声纹与内容评测 | test-clean 与 dev-clean 同级，评测权重放在 `data/pretrained/` | [基线比较](algorithms/speechguard/experiments/exp4_baselines.py) · [WAV 评测](algorithms/speechguard/experiments/eval_fnr.py) · [MP3 评测](algorithms/speechguard/experiments/eval_fnr_mp3.py) |
| 跨语料评测 | VCTK 0.92 的 `wav48_silence_trimmed/`、`txt/` 放在 `data/vctk/`。志愿者数据需另获授权，置于 `data/self_recorded/` | [VCTK](algorithms/speechguard/experiments/exp7_vctk_full.py) · [志愿者实验](algorithms/speechguard/experiments/exp12_volunteers.py) |
| 信道与恢复 | test-clean、评测权重及对应实验缓存 | [信道构造](algorithms/speechguard/experiments/exp8_channel_cases.py) · [机制分析](algorithms/speechguard/experiments/exp10_mechanism_improve.py) · [残留词定位](algorithms/speechguard/experiments/exp13_integrity.py) |

在完整环境的算法目录下执行 `python experiments/exp2_reducing_attack.py` 可单独运行映射仿真。重跑实验会更新同名结果文件，建议使用独立工作副本。[主表脚本](algorithms/speechguard/experiments/exp3_main_table.py)依赖中间结果，当前版本仍保留旧的志愿者占位逻辑，单独执行不能生成完整定稿表。志愿者结果需对照实验 12 的输出。

**数据口径说明**　志愿者清单包含 11 人、693 个切片，主评测使用 A、C、D 三部分共 660 句。平均加密覆盖率在历史 Markdown 和 JSON 中分别为 21.4% 和 34.25%，原始统计口径待核对，不作为结论。

### 已验证范围

| 环境 | 实测情况 |
|---|---|
| Windows · Python 3.13.9 · Node.js 24.14.0 | 轻量请求、下载和固定参数样例对比通过。预处理、语音活动检测、频谱扭曲共 30 项测试通过 |
| Python 3.10.22 · Torch 2.8.0 · Transformers 5.20.2 · Gradio 6.30.0 | 使用本地缓存完成转写、词级增删、发布、三角色试听和两种授权恢复。此前完整环境记录为 13 项通过。本次离线复测 10 项通过、3 项依赖真机服务的测试跳过，Vite 生产构建通过 |
| 本机 CPU 与 CUDA | 已分别验证完整推理。一次 CUDA 联调中，3.105 秒样例的保护与检测请求耗时约 1.52 秒，不含模型冷启动。44.1 kHz 实录文件与 48 kHz 重采样文件均通过处理接口 |

平台自动化录音测试通过样例 PCM 模拟采集。浏览器的麦克风权限、设备选择及实际收音需在演示机上单独验证。尚未在全新机器上从零安装并下载全部权重。模型加载日志曾提示 Wav2Vec2 缺少 `masked_spec_embed`、BERT 存在额外的 `pooler` 参数，上述验证在这些提示下完成。

**识别局限**　英文短句中的姓名、口音与数字串可能被误转写，词表和实体识别会受上游错误影响。自动检测还可能将人名判为机构名。保留论文复现使用的识别流程，另提供人工校正保护区间的入口。保护 0 段只表示当前流程没有命中，发布前请核对原音、时间轴和公开版。

### 执行测试

保持完整服务运行并安装前端依赖。在仓库根目录用 PowerShell 执行以下命令。脚本会开启真实接口测试并构建前端。

```powershell
$env:SG_FULL = '1'
powershell -NoProfile -File .\scripts\check-speechguard.ps1
```

在已激活的算法环境中，从仓库根目录执行以下命令验证声学模块。

```powershell
cd algorithms/speechguard
python -m pip install pytest
python -m pytest tests/test_preprocess.py tests/test_vad.py tests/test_warping.py -q
```

<a id="files"></a>

## 9. 代码与附加文档

- **算法**　[源码](algorithms/speechguard/src/) · [发布与恢复](algorithms/speechguard/src/pipeline.py) · [实验结果](algorithms/speechguard/experiments/results/) · [单元测试](algorithms/speechguard/tests/)
- **平台**　[方法配置](public/methods/speechguard.json) · [样例文件](public/samples/speechguard/) · [分角色结果生成](algorithms/speechguard/showcase.py) · [平台测试](tests/speechguard.test.js) · [录音测试](tests/microphone.js)
- **课程文档**　[平台使用说明](docs/使用说明.md) · [算法接入规范](docs/算法接入规范.md) · [接入自查清单](docs/接入自查清单.md) · [算法提交指南](docs/算法提交指南.md) · [小组 README 模板](docs/小组README模板.md)
