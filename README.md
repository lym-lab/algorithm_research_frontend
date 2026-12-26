# 第 N009 组 · Countering Neural Audio Codec Distortions in Watermarking with Adaptive Restorations

**声印实验室 Soundprint Lab**　·　何昊东独立完成　·　[下载运行包](https://pan.quark.cn/s/133585aa89de)（QZvs）　·　[实验分析](docs/soundprint/analysis.md)　·　[逐条复核](docs/soundprint/研究记录.md) · [五项补充研究](docs/soundprint/evidence/README.md)

**30 位实验揭示了逐位准确与整条识别的差异。** DAC 扩展解码有 444/1,310 条完整读回（33.89%），EnCodec 虽读对 71.42% 的位，却没有一条全部正确。扩展解码单独评估，不归入恢复网络的收益。

**压缩后，水印还能完整读回吗？** 在 1,310 条 LJSpeech 留出音频上，DAC 10 位第 16 轮采用 25% 混合恢复，完整读回从 **256 条增至 316 条**（19.54% → 24.12%）。其中 90 条由错变对，30 条由对变错，净增 60 条。该轮次是已观察的结果，存在选参偏差。

|交付内容|如何核对|
|---|---|
|13,100 条音频，两个压缩器，10 位与 30 位两条路线|[数据划分与实验边界](docs/soundprint/研究记录.md)|
|累计核实 118 个训练轮次，30 位 66 轮、10 位 52 轮；12 组推理权重|[30 位逐轮索引](docs/soundprint/epochs30.csv) · [训练曲线](docs/soundprint/validation.svg) · [权重校验表](docs/soundprint/weights.csv)|
|30 位留出 2,620 条，8 条读回路径|[DAC 30 位](docs/soundprint/dac30.jsonl) · [EnCodec 30 位](docs/soundprint/encodec30.jsonl)|
|10 位留出 2,620 条，10 条读回路径|[DAC](docs/soundprint/dac.jsonl) · [EnCodec](docs/soundprint/encodec.jsonl) · [统计复算](tests/soundprint.test.js)|

### 首次运行 · Windows x64

1. 安装 Python 3.12 x64（含 py 启动器）和 Node.js 24 LTS。下载本分支源码并解压，或运行 `git clone -b soundprint-submission https://github.com/hhd62409-bit/algorithm_research_frontend.git`。
2. 将夸克中的两个原始 ZIP 放到系统下载目录或项目根目录，保留文件名。双击 [setup.cmd](setup.cmd)，首次安装需要网络获取前端依赖。安装后可用 [check.cmd](check.cmd) 复查依赖和 12 组权重。
3. 双击 [start.cmd](start.cmd)，等浏览器打开。在课程页点「用样例试一试」→「开始处理」，或点「进入专业实验室」。保持窗口开启，按 Ctrl+C 停止。端口 5173 和 18768 需要空闲。手动安装及外部运行目录见第 5、6 节。

只想复算现有数据时，在根目录运行 `npm.cmd install` 和 `npm.cmd test`，无须下载权重。

## 1. 小组与项目

声印实验室 Soundprint Lab

**N009 · 何昊东（独立完成）**　|　方法 ID `soundprint`　|　v1.0.0　|　内容水印

音频经过神经编解码器后，即使仍能听懂，水印也可能无法完整读回。本项目用同一条音频追踪从嵌入到压缩、恢复和解码的每一位变化。

[方法配置](public/methods/soundprint.json) · [HTTP 服务](algorithms/soundprint/serve.py) · [推理代码](algorithms/soundprint/core/) · [实验设计与结果](docs/soundprint/研究记录.md) · [真实样例](public/samples/soundprint/) · [课程平台操作说明](docs/使用说明.md)

[GitHub 用户 hhd62409-bit](https://github.com/hhd62409-bit) · [本组 Fork](https://github.com/hhd62409-bit/algorithm_research_frontend) · [提交分支 soundprint-submission](https://github.com/hhd62409-bit/algorithm_research_frontend/tree/soundprint-submission)。何昊东独立负责论文分析、数据准备、模型训练与评估、华为云部署、自研工作台和课程平台接入。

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

|工作|完成情况与复核入口|
|---|---|
|30 位水印|接入嵌入、压缩器识别、专家恢复与扩展解码。[推理实现](algorithms/soundprint/core/)|
|10 位全量训练|两台华为云 T4，10,480 条训练、1,310 条验证、1,310 条留出。两个压缩器各从第 14 轮分出 L1 和联合损失两条路径，分别续训 6 轮，共计 52 个训练轮次。[训练记录](docs/soundprint/curves.csv)|
|实验界面|[专业工作台](algorithms/soundprint/studio/)与[课程平台入口](src/pages/MethodPage.jsx)共用 CPU 服务。平台保留原始标准流程。|

- 另完成 1×1 瓶颈结构试验、纯恢复和混合恢复对照、第 14 轮起的联合损失消融及错误位迁移分析。两种压缩器各有 10 / 30 位、每种组合 3 个可选轮次。联合损失保留为研究对照，未上架。

### 30 位训练工作量

|30 位训练路径|计入轮次|计数依据|
|---|---:|---|
|EnCodec 专家 · 频谱 L1|27|第 1–27 轮。最低验证损失出现在第 26 轮，工作台保留第 26 轮。|
|DAC 专家 · 频谱 L1|20|第 1–20 轮。依据逐轮记录，不按权重文件名累计。|
|加入解码损失的独立分支|4|各自从第 5 轮出发，仅计第 6、7 轮。|
|CNN 结构对照|10|每种压缩器独立训练 5 轮。|
|共享恢复模型|5|同一模型覆盖两种压缩器，只计一次。|
|合计|**66**|47 轮主线，19 轮分支及对照。|

[补充实验](docs/soundprint/evidence/README.md)另整理 12,366 条历史记录，覆盖五档码率、四条压缩链路、换消息配对和频谱诊断。跨表共 17,606 条记录，含重复音频与对照条件。64 条验证音频频谱误差均下降，其中 29 条解码退化。

118 是不同模型、分支的训练轮次之和，不代表单个模型的训练长度。两种位长共 5,240 条记录，对应同一批 1,310 条语音的四种条件。[计数方法与验证边界](docs/soundprint/研究记录.md)

### 研究演进

1. **30 位探索**　对照直接解码、自动路由恢复和扩展读回。历史 DAC 扩展路径完整读回 444/1,310，EnCodec 同路径为 0/1,310。扩展解码直接读取压缩谱特征，单列统计。
2. **10 位全量训练**　更换配套嵌入器与解码器，核查 1×1 瓶颈结构，重新生成缓存。第 14 轮后每种压缩器分别续训两条分支。每个检查点的两种恢复比例共用权重。
3. **配对验证与交付**　逐条追踪新增和丢失，核查 CPU 与云端样例，保留真实退化案例。12 组权重覆盖两种位长及两种压缩器，每种组合 3 轮。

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

- [问题、改进与对照分析](docs/soundprint/analysis.md) · [图表生成脚本](docs/soundprint/figures.py) · [安装及启动逻辑](algorithms/soundprint/launch.py)

- [实验设计与负结果](docs/soundprint/研究记录.md) · [独立环境验收](docs/soundprint/N009.md) · [模型清单](docs/soundprint/weights.csv) · [留出统计](docs/soundprint/results.csv) · [课程使用说明](docs/使用说明.md)
- [配对训练](algorithms/soundprint/research/paired/)和[留出评估](algorithms/soundprint/research/holdout/)为研究代码，训练缓存及续训断点不包含在推理包中。[原工作台源码](algorithms/soundprint/studio/)与[效果截图](docs/soundprint/studio.png)用于核对。
