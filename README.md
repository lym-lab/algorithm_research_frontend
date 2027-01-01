# 第 N009 组 · Countering Neural Audio Codec Distortions in Watermarking with Adaptive Restorations

**声印实验室 Soundprint Lab** · [查看作品集（PDF，10 页）](docs/soundprint/Soundprint-Lab-Portfolio.pdf) · [下载运行包](https://pan.quark.cn/s/133585aa89de)（提取码 QZvs） · [实验记录](docs/soundprint/研究记录.md) · [补充实验](docs/soundprint/evidence/README.md)

音频压缩后，水印只错一位，能算恢复成功吗？如果要靠整串消息匹配版权标识，这条音频就无法通过核验。因此我在复现时同时记录了两个结果：每一位读得准不准，以及整条消息能不能原样读回。

以 DAC 压缩的 10 位水印为例。1,310 条留出音频中，直接解码有 256 条全对。用第 16 轮模型混合恢复后，90 条从有错变为全对，另有 30 条从全对变为有错，最终全对 316 条。这个轮次是在查看过留出结果后选来展示的，下面另列第 20 轮的同轮对照。

### 首次运行 · Windows x64

1. 安装 Python 3.12 x64（含 py 启动器）和 Node.js 24 LTS。下载本分支源码并解压，或运行 `git clone -b soundprint-submission https://github.com/hhd62409-bit/algorithm_research_frontend.git`。
2. 将夸克中的两个原始 ZIP 放到系统下载目录或项目根目录，保留文件名。双击 [setup.cmd](setup.cmd)，首次安装需要网络获取前端依赖。安装后可用 [check.cmd](check.cmd) 复查依赖和 12 组权重。
3. 双击 [start.cmd](start.cmd)，等浏览器打开。在课程页点「用样例试一试」→「开始处理」，或点「进入专业实验室」。保持窗口开启，按 Ctrl+C 停止。端口 5173 和 18768 需要空闲。手动安装及外部运行目录见第 5、6 节。

只想复算现有数据时，在根目录运行 `npm.cmd install` 和 `npm.cmd test`，无须下载权重。

## 1. 小组与项目


何昊东（N009，个人项目） · 内容水印 · 方法 ID `soundprint` · v1.0.0

[GitHub 用户 hhd62409-bit](https://github.com/hhd62409-bit) · [本组 Fork](https://github.com/hhd62409-bit/algorithm_research_frontend) · [提交分支 soundprint-submission](https://github.com/hhd62409-bit/algorithm_research_frontend/tree/soundprint-submission)

我从 Timbre 的预训练权重开始，复现压缩后的频谱恢复过程，比较 EnCodec 和 DAC 两种压缩条件，并把推理服务接入课程平台。项目中使用了 Codex 辅助编写和调试代码、管理实验、复算数据及整理文档。

[方法配置](public/methods/soundprint.json) · [HTTP 服务](algorithms/soundprint/serve.py) · [推理代码](algorithms/soundprint/core/) · [实验设计与结果](docs/soundprint/研究记录.md) · [真实样例](public/samples/soundprint/) · [课程平台操作说明](docs/使用说明.md)

启动本地服务后，从[课程方法页](http://127.0.0.1:5173/#/methods/soundprint)选择「运行方法」完成上传、处理和下载，或点「进入专业实验室」在新标签页分析波形、频谱与逐位变化。两个入口共用推理服务，独立选择音频和参数，不自动同步。

![声印实验室专业工作台](docs/soundprint/studio.png)

## 2. 论文与代码来源

- 2026 年论文为 Park、Nguyen 与 Jung 的 [Countering Neural Audio Codec Distortions in Watermarking with Adaptive Restoration](https://www.isca-archive.org/interspeech_2026/park26d_interspeech.pdf)。根据论文思路自行实现幅度谱恢复及专家选择。未获得作者原始训练工程，无法确认完全相同的水印长度、模型和训练条件。
- 基础组件为 [Timbre](https://github.com/TimbreWatermarking/TimbreWatermarking)、[EnCodec](https://github.com/facebookresearch/encodec)、[DAC](https://github.com/descriptinc/descript-audio-codec)、[LJSpeech](https://keithito.com/LJ-Speech-Dataset/) 和 [课程平台](https://github.com/lym-lab/algorithm_research_frontend)。各组件与权重遵循各自上游授权，运行资源仅供授权范围内复核。

|组件|版本与授权记录|
|---|---|
|Timbre 水印|[GPL-3.0 源码许可](https://github.com/TimbreWatermarking/TimbreWatermarking/blob/main/LICENSE)。运行包 v1 固定了推理子集，上游原始提交号未确认。|
|EnCodec 0.1.1|[发行包许可 CC BY-NC 4.0](docs/soundprint/licenses/encodec-0.1.1.dist-info.txt)|
|Descript Audio Codec 1.0.0|[发行包 MIT 许可](docs/soundprint/licenses/descript_audio_codec-1.0.0.dist-info.txt)|
|LJSpeech 1.1|[数据集说明及公共领域声明](https://keithito.com/LJ-Speech-Dataset/)|
|课程前端|[接入前的基准提交](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7)|

以上源码许可不自动涵盖所有预训练权重。复用前请核对对应发布条款。

## 3. 本组实现内容

### 为什么保留两种水印长度

最初使用的 Timbre 权重接收并输出 30 位消息。在 EnCodec 实验里，扩展解码读对了 71.42% 的位，但 1,310 条消息中没有一条全对。我回头核对了模型的输入输出维度和论文中的位长说明。论文没有给出足以确认所用位长的信息，所以我保留了 30 位结果，又用配套的 10 位嵌入器和解码器重建缓存。两组实验同时换了权重，不能把结果差异全部归因于位长。[配置核查](docs/soundprint/evidence/04-model.md)

### 为什么比较两种损失函数

在 64 条 EnCodec 验证音频上，恢复后的频谱误差全部降低，其中 29 条却比恢复前读错了更多位。这让我想检验一个问题：如果训练时直接惩罚解码错误，能否多恢复几条完整消息？

10 位实验中，我让每种压缩器的两个分支从同一份第 14 轮权重出发。一个分支继续优化频谱 L1，另一个加入解码损失，各训练 6 轮。到第 20 轮，两种压缩器的联合损失分支都落后于 L1 分支，演示系统因此保留 L1 模型。[逐条诊断](docs/soundprint/evidence/03-diagnosis.md) · [对照分析](docs/soundprint/analysis.md)

### 训练和运行环境

两台华为云 T4 分别承担两种压缩器的实验。LJSpeech 的 13,100 条音频按 10,480 / 1,310 / 1,310 划分为训练、验证和留出集。30 位主线及对照合计 66 轮，10 位各分支合计 52 轮，共 118 个训练轮次。每个模型的实际训练长度见[30 位索引](docs/soundprint/epochs30.csv)和[10 位训练记录](docs/soundprint/curves.csv)。

[课程入口](src/pages/MethodPage.jsx)和[专业工作台](algorithms/soundprint/studio/)共用[推理服务](algorithms/soundprint/core/)。每种压缩器和位长组合保留三个可选轮次。[模型清单](docs/soundprint/weights.csv)

![验证集曲线，左侧 DAC，右侧 EnCodec，纵轴量程不同](docs/soundprint/validation.svg)

## 4. 输入、输出与参数

|字段|类型与范围|意义|
|---|---|---|
|audio|必填，WAV / FLAC，≤12 MB，≤60 秒，8–96 kHz，1 或 2 声道|转单声道、22,050 Hz，截取前 130,816 点，短音频补零|
|profile|下拉选择，默认 dac_10_16|压缩器、位长、轮次。DAC 8 kbps，EnCodec 6 kbps。见[全部权重与校验值](docs/soundprint/weights.csv)|
|message|字符串，仅 0 和 1|默认 1001111000。30 位示例为 011011001101010011001010100110，切换位长时同步修改|
|blend|字符串 0.25 或 1|预测幅度谱混合权重，剩余部分沿用压缩谱，最后一个频点保持不变|

通过 multipart POST 到 `http://127.0.0.1:18768/process`，字段为 audio、method_id 和 JSON 字符串 parameters。10 位按已知压缩器匹配权重；30 位使用路由器识别专家，以报告 selected 为准。识别到另一专家且缺少该轮次时，请选择两者均有的第 5 或 20 轮。

输出包含逐位图、嵌入音频、压缩音频与解码报告，文件和含义见第 7 节。

## 5. 环境与安装

本次验收环境为 Windows、Intel Core Ultra 5 125H、Python 3.12.7、PyTorch 2.7.1 CPU、Node 24.16、Edge。CPU 路径不需要 CUDA，建议 16 GB 内存，实际最低配置未测。以下命令在仓库根目录的 PowerShell 中执行。

**[夸克网盘下载 N009 运行资源](https://pan.quark.cn/s/133585aa89de)**　提取码 `QZvs`。若页面提示输入提取码，请手动填写。

**必需的运行包** `Soundprint-runtime-v1.zip`（4,707,335,001 字节）。克隆代码后可以查看样例、复算统计；实际推理必须取得此包。解压后应存在 `algorithms/soundprint/runtime/outputs/local-demo/web/index.html`。外部已有 runtime 时，可用环境变量 `SOUNDPRINT_HOME` 指向该 runtime 目录，跳过解压。勿将运行包提交至 Git。

**推荐安装方式**　Windows x64、Python 3.12，如有离线依赖包 `N009-win64-py312-wheels.zip`（380,487,343 字节），两个 ZIP 均放入下载目录。Python 依赖可离线安装，前端 npm 首次安装仍需联网。建议使用较短的英文路径。若只下载了运行包，请先展开下方“没有离线依赖包时的联网安装备选”。以下命令请逐条执行，遇到报错先停止。

```powershell
py -3.12 -m venv .venv
$deps = Join-Path $HOME 'Downloads\N009-win64-py312-wheels.zip'
if ((Get-FileHash $deps).Hash -ne '57C7F1DB4865D4E8400A162A1CF387DFF820BA302CB2E7CAE99F46E0D1C1F3C3') { throw '依赖包校验失败' }
.\.venv\Scripts\python.exe -m zipfile -e $deps .venv
.\.venv\Scripts\python.exe -m pip install --no-compile --no-index --find-links .venv/wheels --require-hashes -r .venv/wheels/locked.txt
.\.venv\Scripts\python.exe -m pip check
$zip = Join-Path $HOME 'Downloads\Soundprint-runtime-v1.zip'
if ((Get-FileHash $zip).Hash -ne '941ee0f2768a72bfcb46ebb2fee8d55f1493f4e1fdb6c75c31dd0c5ba86aa103') { throw '运行包校验失败' }
.\.venv\Scripts\python.exe -m zipfile -e $zip algorithms/soundprint
```

<details>
<summary>没有离线依赖包时的联网安装备选</summary>

在创建虚拟环境后，用以下两行替代从 $deps 到 pip install 的步骤，再从 pip check 继续。先单独获取 CPU 版 PyTorch，避免普通软件包也查询专用源。联网方式受下载速度和上游版本影响，未完成全程验证。

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu torchvision==0.22.1+cpu torchaudio==2.7.1+cpu
.\.venv\Scripts\python.exe -m pip install -r algorithms/soundprint/requirements.txt
```
</details>

## 6. 启动与运行

```powershell
.\.venv\Scripts\python.exe -B algorithms/soundprint/serve.py
```

保留服务窗口，查看 [服务状态与轮次](http://127.0.0.1:18768/api/status)。另开终端运行以下命令。

```powershell
npm.cmd install
npm.cmd run dev
```

打开终端显示的地址，在“内容水印”中找到“声印实验室”，或打开[默认端口的方法页](http://127.0.0.1:5173/#/methods/soundprint)。端口变化时保留路径。点击“用样例试一试”再点击“开始处理”。独立环境首次 CPU 推理约两分钟，依硬件和缓存而异。请等待处理完成，避免反复提交。页面可播放、预览并下载结果和参数记录。需要频谱和交互逐位分析时，打开[独立工作台](http://127.0.0.1:18768/)，其默认轮次与课程样例不同。

![课程平台实际运行](docs/soundprint/platform.png)

## 7. 样例与实际结果

### 30 位留出集 · 同一消息的不同读回方式

|30 位路径 · 每列 1,310 条|DAC 位准确率 / 全对条数|EnCodec 位准确率 / 全对条数|
|---|---:|---:|
|压缩后直接读回|76.14% / 0|60.56% / 0|
|第 5 轮 L1，自动路由，25%|76.31% / 0|61.82% / 0|
|第 7 轮加入解码损失，25%|76.84% / 0|63.51% / 0|
|独立扩展解码|85.60% / 444|71.42% / 0|

每列每条路径核对 39,300 位。EnCodec 第 7 轮比直接读回多读对 1,160 位，但未使任何一条消息全对。详见[八条路径的统计](docs/soundprint/results.csv)。

### 同轮次对照 · 10 位留出集

![第 20 轮留出集完整读回，DAC 与 EnCodec 的横轴量程不同](docs/soundprint/holdout.svg)

|路径|DAC 全对条数 / 比例|EnCodec 全对条数 / 比例|
|---|---:|---:|
|直接解码|256 / 19.54%|7 / 0.53%|
|L1 · 100%|280 / 21.37%|8 / 0.61%|
|L1 · 25%|302 / 23.05%|18 / 1.37%|
|联合损失 · 25%|111 / 8.47%|5 / 0.38%|

DAC 第 20 轮降低预测谱权重后，丢失的全对样本由 147 条降至 32 条，新增全对由 171 条降至 78 条，最终多读回 22 条。联合损失在两个压缩器上均退化，未用于演示。

论文表 1 报告 DAC 8 kbps 恢复后完整解码率为 96.15%，项目第 20 轮纯恢复为 21.37%。原文每个模型训练 200 轮，本项目 10 位不同分支累计 52 轮，各自最长训练至第 20 轮。实验条件不同，未达到论文报告效果。[原论文对照、成功与失败案例及局限](docs/soundprint/analysis.md)

### 课程合成音样例

[输入合成音](public/samples/soundprint/input.wav)取自平台自带合成样例。参数为 DAC 10 位、第 16 轮、1001111000、25%。下图从上到下为目标、嵌入后、压缩后和恢复后。压缩后 6/10，恢复后 7/10，第 5 位修正，仍有 3 位错误，单条未全对。合成音用于验证流程，不代表语音测试集效果。

![逐位对照](public/samples/soundprint/bits.png)

下载 [嵌入水印 WAV](public/samples/soundprint/marked.wav)、[压缩后 WAV](public/samples/soundprint/compressed.wav)、[逐位 PNG](public/samples/soundprint/bits.png)、[JSON 报告](public/samples/soundprint/report.json)。恢复作用于解码频谱，不输出虚构的恢复后 WAV。报告包含样本和权重哈希、逐位序列、BER、完整解码状态、增益百分点与一基位置索引。扩展解码仅用于 30 位。

## 8. 验证与已知限制

```powershell
npm.cmd test
npm.cmd run build
.\.venv\Scripts\python.exe -B algorithms/soundprint/smoke.py
```

- [依赖](algorithms/soundprint/requirements.txt)及[真实接口测试](algorithms/soundprint/smoke.py)。服务启动后执行最后一条命令。追加 `--all` 可逐一加载 12 组权重并核对样例解码序列。详见[独立环境验收记录](docs/soundprint/N009.md)。
- 14 项自动测试覆盖平台契约、配置、类型、样例、12 组记录和两种压缩器逐条复算。见[测试代码](tests/soundprint.test.js)、[DAC 记录](docs/soundprint/dac.jsonl)、[EnCodec 记录](docs/soundprint/encodec.jsonl)和[CPU 与云端对照](docs/soundprint/CPU-check.json)。后者属于冻结版指定样例。
- 已通过生产构建、浏览器载入样例和下载 JSON、错误位长、非法权重及损坏音频拒绝测试。云服务器已请求关机。服务仅在本机启动期间可用，一次一个任务；浏览器取消不会中止正在执行的推理。临时音频随请求结束删除，最近 16 组结果在内存中保存，停止服务即清空。

## 9. 附加文档

- [声印实验室作品集（PDF）](docs/soundprint/Soundprint-Lab-Portfolio.pdf)：从一条录音的逐位核验出发，介绍 30 位与 10 位水印实验、118 轮训练、恢复效果对照和系统实现。
- 逐条读回记录按位长和压缩器分开保存。[30 位 DAC](docs/soundprint/dac30.jsonl) · [30 位 EnCodec](docs/soundprint/encodec30.jsonl) · [10 位 DAC](docs/soundprint/dac.jsonl) · [10 位 EnCodec](docs/soundprint/encodec.jsonl)
- [码率、连续转码和换消息实验](docs/soundprint/evidence/README.md) · [云端部署记录](docs/soundprint/evidence/05-cloud.md)

- [问题、改进与对照分析](docs/soundprint/analysis.md) · [图表生成脚本](docs/soundprint/figures.py) · [安装及启动逻辑](algorithms/soundprint/launch.py)

- [实验设计与负结果](docs/soundprint/研究记录.md) · [独立环境验收](docs/soundprint/N009.md) · [模型清单](docs/soundprint/weights.csv) · [留出统计](docs/soundprint/results.csv) · [课程使用说明](docs/使用说明.md)
- [配对训练](algorithms/soundprint/research/paired/)和[留出评估](algorithms/soundprint/research/holdout/)为研究代码，训练缓存及续训断点不包含在推理包中。[原工作台源码](algorithms/soundprint/studio/)与[效果截图](docs/soundprint/studio.png)用于核对。
