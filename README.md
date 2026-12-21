# 第A074组：鲁棒音频水印与剪辑后的消息恢复

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第 A074 组 |
| 选题名称 | A074 · Robust Audio Watermarking Against Manipulation Attacks Based on Deep Learning |
| 成员 | 张辰旭 · [@1523196558zz-max](https://github.com/1523196558zz-max) · 复现论文模型，准备数据集，训练模型并测试基线。集成时间同步和音量补偿算法，负责课程前端接入、华为云部署与系统演示。<br>栾钥强 · [@Linalan11](https://github.com/Linalan11) · 负责鲁棒性优化与验证，通过消融实验比较时间同步和音量补偿的效果。复核剪辑实验与失败案例，整理图表、修订实验报告并复测项目运行流程。 |
| 方法 ID | `a074`（版本 1.0.0） |
| 本组仓库与提交分支 | [本组 Fork](https://github.com/1523196558zz-max/algorithm_research_frontend) · [a074_submission](https://github.com/1523196558zz-max/algorithm_research_frontend/tree/a074_submission) · [分支 README](https://github.com/1523196558zz-max/algorithm_research_frontend/blob/a074_submission/README.md) |

在音乐中嵌入 100 位消息，模拟时间偏移和淡入淡出，比较原始复现、仅同步、同步加音量补偿三种提取方式。课程平台支持上传音乐、试听结果、下载 WAV 与 JSON 报告，也可单独读取改进版音频。

## 2. 论文与代码来源

- **论文名称、作者、年份与论文链接**　论文为 Shuangbing Wen、Qishan Zhang、Tao Hu 和 Jun Li 发表在 IEEE Signal Processing Letters 第 32 卷的 [Robust Audio Watermarking Against Manipulation Attacks Based on Deep Learning](https://doi.org/10.1109/LSP.2024.3501285)（2025，126–130 页）。
- **使用的 baseline/开源项目及版本或提交链接**　算法基线由本组根据论文独立编写并训练，未使用作者代码或预训练权重。未公开的部分网络和处理参数采用近似值。统一前端基于 [lym-lab/algorithm_research_frontend 基础版本](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7)，保留原有 React 界面及两个基础方法。
- **本组算法代码位置或源码仓库及版本链接**　[本分支算法源码与实验记录](algorithms/a074/)对应[方法配置](public/methods/a074.json)中的 1.0.0 版。
- **第三方许可证与引用说明**　FMA 曲目 001893 及改编音频遵循 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)。[数据与许可](algorithms/a074/README.md#数据与许可)列出了音乐和环境声来源。前端和 Python 依赖分别见 [package.json](package.json) 和 [requirements.txt](algorithms/a074/requirements.txt)，各依赖沿用其原许可证。

## 3. 本组实现内容

在论文复现模型上增加时间同步和音量补偿，用同一份权重比较三种提取方式。下文“原始复现”指本组训练的基线。统一前端通过 HTTP 调用算法服务。

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| 水印写入与提取 | 已完成 | [网络与小波变换](algorithms/a074/model.py)、[训练](algorithms/a074/train.py) 和 [正式重训](algorithms/a074/retrain.py)。正式训练使用 2,000 首音乐，训练 10 轮，共 20,000 步。 |
| 时间同步 | 已完成 | [同步序列与保护区](algorithms/a074/sync_frame.py) 用互相关估计偏移。[同步实验](algorithms/a074/runs/sync100/test.csv)记录每种处理下的准确率。 |
| 音量补偿 | 已完成 | [包络估计与补偿](algorithms/a074/fade_frame.py) 在定位后补偿音量衰减。[消融实验](algorithms/a074/runs/fade100/test.csv)对比同一权重下三种提取方式。 |
| 课程平台接入 | 已完成 | [方法配置](public/methods/a074.json)、[方法目录](public/methods/index.json)、[HTTP 服务](algorithms/a074/course_api.py)。平台把音频与参数交给 Python，返回音频和报告。 |
| 独立网页与云端 | 已完成 | [独立实验台](algorithms/a074/demo.py)已在华为云 Flexus X（4 vCPU、8 GiB、Ubuntu 22.04）完成[实际推理和回读验证](algorithms/a074/cloud-verification.txt)。统一前端及 A074 接口也已部署在同一台云服务器，两个网页均通过 [SSH 隧道](algorithms/a074/README.md#华为云部署与访问)访问。以下步骤可在本机独立复现。 |

## 4. 输入、输出与参数

接口接收 `multipart/form-data` 表单。平台自动填写 `method_id=a074`，并把参数编码为 `parameters` 字段中的 JSON 字符串。

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 1 个 WAV、MP3 或 FLAC 音频文件 | 是 | 单声道或双声道，8–96 kHz，11.34–30 秒，最大 16 MiB。读取模式使用改进版 WAV。 |

MP3 解码时额外容许 50 毫秒帧填充。音频统一为 44.1 kHz，取开头 500,000 个采样点。

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `mode` | 枚举（select） | `compare` 或 `read`，默认前者 | 嵌入并对比，或单独读取改进版音频 |
| `bits` | 字符串（textarea） | [配置中的固定 100 位序列](public/methods/a074.json) | 只允许 0 和 1。可换成自己的消息 |
| `lag` | 整数（integer） | 32000，整数范围 −70000 至 70000 | 采样点数，正值右移，负值左移 |
| `fade` | 枚举（select） | 默认 `linear`，另有 `clean`、`quarter`、`log`、`half`、`exp` | 线性、关闭、四分之一正弦、对数、半余弦、指数型 |
| `order` | 枚举（select） | `last` 或 `first`，默认前者 | 先偏移再淡入淡出，或先淡入淡出再偏移 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| `base.wav` | WAV | 原始复现嵌入水印并按所选参数处理后的音频。 |
| `combined.wav` | WAV | 改进版带水印音频，供仅同步和同步加补偿两种方式提取。 |
| `report.json` | JSON | 对比模式含参数、三种预测、正确位数、信噪比及偏移估计。读取模式仅返回提取报告。 |

- **只嵌入水印**　将偏移设为 0，关闭淡入淡出。下载 `base.wav`（原始复现）或 `combined.wav`（同步加补偿）。两种嵌入布局不同。
- **验证独立提取**　重新上传 `combined.wav`，选择“仅读取改进版 WAV”，保留其他参数再运行。该模式从音频估计偏移和曲线，无需原始消息参与解码，仅返回 `report.json`。

## 5. 环境与安装

- **已验证的操作系统、Python 和主要依赖版本**　Windows，Node.js 24.22.3、npm 10.9.4、Python 3.11.9（64 位）、PyTorch 2.8.0+cu126、NumPy 2.4.6、SciPy 1.17.1、SoundFile 0.14.0。云端为 Ubuntu 22.04、Python 3.10.12、PyTorch 2.8.0+cpu。
- **CPU/GPU 型号、CUDA 版本与内存**　本机 Intel Core i7-14650HX、16 GB 内存。训练和批量评测使用 RTX 4060 Laptop 8 GB，PyTorch 使用 CUDA 12.6 构建。网页仅需 CPU，已在 4 vCPU、8 GiB 云端运行，未测试最低配置。
- **依赖文件位置**　[Python 依赖](algorithms/a074/requirements.txt)和[前端依赖](package.json)。前端建议使用 Node.js 22 或更新的 LTS 版本。
- **权重下载来源、版本和放置位置**　本组训练的 20,000 步权重见[百度网盘下载 A074_weights.zip](https://pan.baidu.com/s/1j6SzVCn9NmstU7AGR9qmaA) · 提取码 **`cmpn`**。将压缩包中的 `runs` 合并到 `algorithms/a074/` 下，保留已有记录。仓库不包含权重。

- `algorithms/a074/runs/night_2000/best.pt` 为演示和评测所需的正式权重。
- `algorithms/a074/runs/pilot_20261215_002745/best.pt` 为重训起点。

在解压后的仓库根目录打开 PowerShell。第一行假设权重包在下载目录，已手动解压时跳过该行。

```powershell
Expand-Archive -LiteralPath "$HOME\Downloads\A074_weights.zip" -DestinationPath .\algorithms\a074
cd algorithms/a074
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

在 Linux 上，解压权重后从仓库根目录执行以下命令。

```bash
cd algorithms/a074
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
```

## 6. 启动与运行

1. **启动算法服务**　在上一步的 `algorithms/a074` 目录执行对应系统的命令。

   Windows PowerShell

   ```powershell
   .\.venv\Scripts\python.exe course_api.py
   ```

   Linux

   ```bash
   .venv/bin/python course_api.py
   ```

   打开 [服务状态](http://127.0.0.1:8078/health)，应显示 `a074` 和 `cpu`。如报找不到权重，检查文件路径是否多了一层 `A074_weights`。保持此终端打开。不要用 `start.cmd` 替代这一步，它启动的是独立实验台（8076），课程平台需要 `course_api.py`（8078）。

   算法配置文件位置为 [public/methods/a074.json](public/methods/a074.json)。如果提示无法连接，请检查两个终端是否仍在运行。默认接口为 `http://127.0.0.1:8078/process`，前端允许来源为本机 5173 和 4173 端口。若修改端口，请同步调整方法配置中的 `adapter.endpoint` 或服务的 `ORIGINS`。本机地址应在运行服务的电脑上打开。

2. **安装前端依赖并启动**　在仓库根目录另开终端。

   ```bash
   npm install
   npm run dev -- --port 5173 --strictPort
   ```

   如 PowerShell 提示无法运行 npm.ps1，可把上面两行的 `npm` 换成 `npm.cmd`。 打开 [A074 方法详情](http://127.0.0.1:5173/#/methods/a074)，或从“方法集合”搜索 A074。

3. **第一次运行**　点击“用样例试一试”，加载第 7 节的音乐，保留默认参数，点击“开始处理”。预期依次读对 49、99、100 位。
4. **下载与清理**　在结果区试听音频，点击“下载结果”保存两个 WAV 和一份 JSON 报告。输入不写入磁盘，最近四次结果暂存在内存中。分别在两个终端按 Ctrl+C 停止服务，清空服务缓存。浏览器下载的文件需自行删除。

**其他入口**　独立实验台可在 `algorithms/a074` 中运行 [start.cmd](algorithms/a074/start.cmd)，打开 [本机独立网页](http://127.0.0.1:8076/)。云端演示需先建立[授权 SSH 隧道](algorithms/a074/README.md#华为云部署与访问)，再访问[云端统一前端](http://127.0.0.1:15173/#/methods/a074)或[云端独立网页](http://127.0.0.1:18076/)。本机运行不需要华为云账号。

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| Tommy Jay《Memories》· FMA 001893 | [单声道输入 WAV](public/samples/a074/input.wav) | [改进版实际输出 WAV](public/samples/a074/combined.wav) | `mode=compare`，默认 100 位消息，`lag=32000`，`fade=linear`，`order=last` | 先右移再线性淡入淡出，原始复现、仅同步、同步加补偿依次读对 49、99、100 位。 |

默认水印为 `0101000001111011100110111001111000011100010001001100010010010100000011011010110010011101010000011000`。重新上传上表输出并选择读取模式，可将报告中的预测与该序列逐位比较。

100 首测试音乐中，相同处理条件下三种方法的位准确率为 49.27%、96.82%、99.53%。[模拟组合剪辑后转 MP3](algorithms/a074/runs/edit100/summary.csv)时，联合方法的位准确率为 99.36%，91 首完整恢复。裁去开头 2 秒时 0 首完整恢复。未处理时原始复现的位准确率更高。预测出 100 位无法单独证明水印存在。

## 8. 验证与已知限制

- **实际执行过的测试与结果**　本地从解压后的项目恢复正式权重，前端 6 项测试、Python 14 项测试和生产构建均通过。未提供正式权重时，Python 的真实样例测试会跳过，不能据此判定模型已可运行。 本机浏览器通过课程平台处理默认样例，单次约 4.2 秒。下载的改进版 WAV 与公开样例逐字节一致，重新上传后完整提取 100 位。该次耗时包含浏览器与接口之间的传输，实际耗时取决于设备。
- 另用一首验证集 MP3 测试上传，将水印换为 50 组 `10`，偏移设为 −12,000，选择半余弦曲线和先淡入淡出。下载的报告与参数记录五项一致。该测试曲目未随仓库分发。
- **接口当前是否可用，运行时段或访问条件**　本机接口随服务进程启动。华为云两项服务已设为开机自启，仅限有权限的用户在实例运行并建立 SSH 隧道后访问。云端浏览器实测完成示例对比、下载与 100 位回读。云端版按内容匹配相同样例，使用服务器副本重新计算，其他音频正常上传。
- **已知问题、尚未实现或尚未验证的部分**　SSH 连接曾中断，原网页演示也曾超时，重试后通过。正式演示前建议先试跑。未验证真实短视频平台转码效果或无水印误报率。
- **耗时、资源需求及取消操作的行为**　云端耗时另受网络影响。每个服务串行推理，取消等待后已开始的计算可能继续。

仓库根目录执行 `npm test` 和 `npm run build`。在 `algorithms/a074` 下使用已安装依赖的 Python 执行 `python -m unittest discover -v`。数据集、第三方来源及评测流程参见[算法运行和复现实验说明](algorithms/a074/README.md)。

## 9. 附加文档

下载项目后，可在浏览器直接打开四份离线实验报告。GitHub 网页可能只显示 HTML 源码。

[复现与论文对照](algorithms/a074/runs/test100/report.html) · [同步实验](algorithms/a074/runs/sync100/report.html) · [音量补偿实验](algorithms/a074/runs/fade100/report.html) · [剪辑与逐曲分析](algorithms/a074/runs/edit100/report.html)

[算法、权重校验与训练步骤](algorithms/a074/README.md) · [课程平台配置](public/methods/a074.json) · [云端验证记录](algorithms/a074/cloud-verification.txt) · [PR 模板](.github/pull_request_template.md)

[课程平台使用说明](docs/使用说明.md) · [接入规范](docs/算法接入规范.md) · [自查清单](docs/接入自查清单.md) · [提交指南](docs/算法提交指南.md) · [小组 README 模板](docs/小组README模板.md) · [贡献指南](CONTRIBUTING.md)
