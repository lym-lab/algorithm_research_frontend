# 第53组：DTCWT–FrCT 音频水印复现（A053）

## 1. 小组与项目

| 信息 | 本组填写 |
| --- | --- |
| 组号 | 第 53 组 |
| 选题名称 | DTCWT–FrCT 音频水印复现（A053） |
| 成员 | 夏千雯、王妤文 |
| 方法 ID | `group_53_a053_audio_watermark` |
| 本组仓库与提交分支 | [Amao-O/algorithm_research_frontend · group_53_submission](https://github.com/Amao-O/algorithm_research_frontend/tree/group_53_submission) |

### 成员分工

| 成员 |主要工作 |
| :---:  | --- |
| 夏千雯  | DTCWT–FrCT 音频水印算法的论文复现，负责水印嵌入、盲提取及 MPI 并行实验。参与鲁棒性改进，重点负责采样移位分析、帧偏移估计及验证。 |
| 王妤文  | 参与鲁棒性方案的设计与实现，重点负责 MP3 重编码实验、量化参数对比，以及恢复率与音质评估。同时负责 HTTP 接口、前端接入和样例验证。 |

两人共同完成压缩与移位的组合实验，复核数据，并整理 README 中的实验结果和局限。

本组复现了一种数字音频水印方法，可在 44.1 kHz 单声道 PCM16 WAV 中嵌入短文字，并在只提供带水印 WAV 和水印位数的情况下提取水印。项目提供本地网页演示、批量鲁棒性实验及 MPI 并行处理，用于验证水印恢复效果并比较不同进程数下的处理耗时。

## 2. 论文与代码来源

- 复现论文为 Yamni 等人于 2023 年在 *Scientific Reports* 发表的 [An efficient watermarking algorithm for digital audio data in security applications](https://doi.org/10.1038/s41598-023-45619-w)。
- 本组根据论文独立实现算法。FrCT 基矩阵构造参照 [2020 年 FrCT 论文](https://doi.org/10.1016/j.sigpro.2020.107509)，量化推导对照 [2022 年音频水印论文](https://doi.org/10.1016/j.eswa.2022.117325)。
- 代码使用 [`dtcwt` 0.14.0](https://pypi.org/project/dtcwt/0.14.0/) 提供的一维滤波器，第三方许可见 [`dtcwt` 项目仓库](https://github.com/rjw57/dtcwt)。前端基于[课程平台仓库](https://github.com/lym-lab/algorithm_research_frontend)接入。
- 本组源码位于[本提交分支的 `algorithms/` 目录](algorithms/)。平台样例素材来源与许可见第 7 节。

## 3. 本组实现内容

本组实现了 modified Henon 掩码、五层 DTCWT、FrCT、平方能量量化，以及 WAV 水印嵌入和盲提取。平台演示启用了重建后校准，余量为 0.20 个量化步长。这是本组为改善 PCM16 写盘后水印恢复引入的工程修正。滤波器组、FrCT 对称化及参数外推的选择见[算法实现说明](algorithms/README.md)。

| 功能 | 完成状态 | 实现位置与验证方式 |
| --- | --- | --- |
| WAV 水印嵌入与盲提取 | 已完成 | [水印实现](algorithms/src/watermark.py)；使用对应的输入和输出 WAV 验证无攻击恢复 |
| 平台接口与网页接入 | 已完成 | [接口实现](algorithms/api.py)与[方法配置](public/methods/group_53_a053_audio_watermark.json)；验证嵌入、WAV 下载、盲提取及报告下载 |
| MPI 分帧处理 | 已完成 | [MPI 入口](algorithms/src/mpi_watermark.py)；在华为云 ECS 上完成 1、2、4 进程重复计时 |
| 论文鲁棒性结果复现 | 部分完成 | [批量实验入口](algorithms/run_experiments.py)与[多曲目结果](algorithms/results/five_music_results.csv)；已测试加噪、MP3 重编码和采样移位，部分结果仍与论文有差距 |
| DTCWT–FrCT 鲁棒性改进 | 已完成命令行验证 | [盲增益与帧偏移补偿](algorithms/README.md#原格式的盲增益与帧偏移补偿)及 [L2 范数对照](algorithms/PAPER_REPRODUCTION.md#论文表-716-的对照结果) |

## 4. 输入、输出与参数

以下三张表对应网页演示使用的平方能量版本。

| 输入字段 | 素材类型与格式 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `audio` | 44.1 kHz 单声道 PCM16 WAV | 是 | 单文件最多 6 MiB。每 486 个采样点承载一位，容量随素材长度变化。嵌入时上传原始 WAV，提取时上传带水印 WAV。 |

| 参数字段 | 类型 | 默认值与范围 | 作用 |
| --- | --- | --- | --- |
| `mode` | 下拉选项 | 默认 `embed`，可选 `embed`、`extract` | 选择嵌入或盲提取。 |
| `watermark` | 字符串 | 默认 `A053`，1–16 个字符 | 仅嵌入时使用。按 UTF-8 转成比特，实际位数见嵌入报告，并受素材容量限制。 |
| `bit_count` | 整数 | 默认 `32`，范围 1–5,444 | 仅提取时使用。填写嵌入报告中的实际位数，并受素材容量限制。 |

| 输出 | 文件类型 | 含义 |
| --- | --- | --- |
| `watermarked.wav` | WAV | 嵌入操作生成的带水印音频，采样率、声道和时长与输入一致。 |
| `report.json` | JSON | 嵌入报告记录实际位数；提取报告记录位数、恢复比特和可解码的 UTF-8 文字。 |

盲补偿与 L2 范数候选通过命令行运行。提取时填写原载荷位数，并按嵌入时的能量定义选择判决方式。报告记录实际恢复的比特、缺失位数、增益和帧偏移。 [复跑命令](algorithms/PAPER_REPRODUCTION.md#复跑)

## 5. 环境与安装

- 网页演示使用 Python 3.12、Node.js 24、pnpm 11.25.0，在 CPU 上运行。华为云 MPI 实测环境为 Ubuntu 24.04.4 LTS、4 vCPU、Python 3.12.3 和 mpi4py 4.1.1。
- 核心依赖为 NumPy 1.26.4、SciPy 1.15.3、dtcwt 0.14.0。依赖文件见[算法依赖](algorithms/requirements.txt)、[HTTP 服务依赖](algorithms/requirements-api.txt)和 [MPI 依赖](algorithms/requirements-mpi.txt)。
- 无需下载模型权重。MPI 实验需要 Open MPI，MP3 鲁棒性实验需要带 `libmp3lame` 的 FFmpeg。

以下命令从仓库根目录执行。

**Windows（命令提示符 CMD）**

```cmd
cd algorithms
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-api.txt
cd ..
npm.cmd install -g pnpm@11.25.0
pnpm.cmd install --frozen-lockfile --ignore-scripts
```

若系统只提供 `python` 命令，且 `python --version` 显示 3.12，可用 `python` 创建虚拟环境。已安装指定版本的 pnpm 时，可跳过全局安装命令。

**Linux（包括华为云 ECS）**

```bash
cd algorithms
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-api.txt
cd ..
npm install -g pnpm@11.25.0
pnpm install --frozen-lockfile --ignore-scripts
```

## 6. 启动与运行

1. **启动算法服务。** 从仓库根目录执行对应命令。

   Windows CMD

   ```cmd
   cd algorithms
   set "OPENBLAS_NUM_THREADS=1"
   .venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
   ```

   Linux

   ```bash
   cd algorithms
   OPENBLAS_NUM_THREADS=1 .venv/bin/python -m uvicorn api:app --host 127.0.0.1 --port 8000
   ```

   Windows PowerShell

   ```powershell
   cd algorithms
   $env:OPENBLAS_NUM_THREADS = '1'
   .\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
   ```

   [方法配置](public/methods/group_53_a053_audio_watermark.json)中的 `adapter.endpoint` 默认为 `http://127.0.0.1:8000/process`。公开部署时需填写可访问的 HTTPS 接口，并通过 `A053_ALLOWED_ORIGINS` 设置实际前端来源。多个来源用逗号分隔，默认允许本机的 5173 和 4173 端口。

2. **启动前端。** 保留后端窗口，另开终端，从仓库根目录运行 `npm run dev -- --port 5173 --strictPort`。Windows 可运行 `npm.cmd run dev -- --port 5173 --strictPort`。也可直接运行 `npm.cmd run dev`，端口 5173 空闲时 Vite 会使用该端口。打开 `http://127.0.0.1:5173/#/methods/group_53_a053_audio_watermark` 进入本组方法页面。

3. **完成第一次处理。** 选择「用样例试一试」，保持「嵌入水印」和默认文字 `A053`，点击「开始处理」。下载生成的 WAV 后，切换到「盲提取水印」，上传该 WAV，并将位数设为 `32`。下载 JSON 报告可看到恢复文字和 32 位水印。如需试验经过压缩的水印，请用命令行运行盲补偿。如果 WAV 曾转成 MP3，先将其解码为 44.1 kHz 单声道 PCM16 WAV。

4. **保存与清理结果。** WAV 和 JSON 均可在结果区域下载。服务端把结果保存到临时目录，下载有效期为一小时。到期目录会在后续处理请求中清理，服务退出时会清理临时结果。

离线 WAV 验证、批量实验及 MPI 启动命令见[算法运行与实验说明](algorithms/README.md)。

## 7. 样例与实际结果

| 样例 | 输入链接 | 输出链接 | 参数 | 观察重点 |
| --- | --- | --- | --- | --- |
| 爵士片段嵌入 `A053` | [原始 WAV](public/samples/group_53_a053_audio_watermark/input.wav) | [带水印 WAV](public/samples/group_53_a053_audio_watermark/output.wav) | 嵌入 `A053`，盲提取 `32` 位，校准余量 `0.20` | 实测 32 位全部恢复。前 32 个承载帧的 SNR 为 18.88 dB，其余样本逐点一致。 |

平台样例取自 Ignacio Tapia Carmagnani 的 [*Anticipating Gold*](https://freemusicarchive.org/music/ignacio-tapia-carmagnani/summer-is-on-its-way/anticipating-gold/) 录音 0–8 秒，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。原始 MP3 经裁剪并转换为 44.1 kHz 单声道 PCM16，输出 WAV 在此基础上嵌入了水印。

| 阶段 | 结果 |
| --- | --- |
| DTCWT–FrCT 嵌入与盲提取 | 按论文判决规则推导量化和缩放公式，完成 WAV 闭环。公开公式与本组采用的解释见[论文复现核查](algorithms/PAPER_REPRODUCTION.md#公式与变换的可核查范围)。 |
| PCM16 写盘后校准 | 五首 60 秒替代曲目每首嵌入 5,444 位，无扰动平均 BER 从 0.19% 降至 0%。[逐曲目数据](algorithms/results/five_music_results.csv) |
| MPI 并行验证 | 1、2、4 进程各跑三次，输出 WAV 的 SHA-256 一致。4 进程相对 1 进程的嵌入、提取加速比分别为 3.84×、3.77×。[华为云实验](algorithms/README.md#华为云-ecs-重复计时) |
| 原格式盲补偿 | 五首长音频经 128 kbps MP3 后，BER 从 47.42% 降到 11.20%；右移 5 点由 40.10% 降到 0%。[增益与帧偏移补偿](algorithms/README.md#原格式的盲增益与帧偏移补偿) |
| L2 范数量化对照 | 保留 DTCWT–FrCT 与每帧一位的结构，改用 L2 范数并做 PCM16 校准和盲补偿。六首长音频的 128 kbps MP3 BER 为 0.43%（139/32,664 位）。[完整论文条件对照](algorithms/PAPER_REPRODUCTION.md#论文表-716-的对照结果) |

## 8. 验证与已知限制

- **批量提取。** 在一段 60 秒爵士样本上，逐帧和批处理恢复的 5,444 位完全一致。单线程提取核心的 CPU 时间中位数由 16.03 秒降到 0.287 秒。既有华为云 MPI 计时使用早期实现。
- **Python 与 MPI 验证。** 30 项 Python 测试通过。平台样例使用 1、2 个 MPI 进程各运行一次，均恢复了 725/725 位，两个输出 WAV 的 SHA-256 一致。
- **前端检查。** `npm test` 的 6 项测试全部通过，`npm run build` 通过，本组方法 JSON 通过平台配置校验。
- **实际处理。** 已在本地 Vite 与 Python 服务验证样例加载、嵌入、WAV 下载、盲提取和报告下载。华为云 ECS 上的本机 HTTP 闭环也恢复了全部 32 位及文字 `A053`。
- **接口可用性。** 当前配置指向运行机器的 `127.0.0.1:8000`。评审可按第 5、6 节在本机启动，也可通过 SSH 端口转发访问已启动的服务。
- **已知限制。** 当前接口接收指定格式的 WAV。论文报告的 MP3 零误码及回声、随机置零和变速结果仍未完整复现。L2 范数结果为本组对照。华为云 8、16 进程计时仍待验证。
- **资源与取消。** 服务同一时间处理一个任务。浏览器取消等待后，已经开始的后端计算仍可能完成。结果保留与清理方式见第 6 节。

自查前端和 Python 测试时，可从仓库根目录执行：

```bash
npm test
npm run build
cd algorithms
.venv/bin/python -m unittest discover -s tests -v
```

Windows CMD 下的 Python 测试命令为 `.venv\Scripts\python.exe -m unittest discover -s tests -v`。

## 9. 附加文档

- [算法实现、接口及实验命令](algorithms/README.md)
- [五首实验曲目的素材准备与哈希核对](algorithms/README.md#准备五首实验音频)
- [论文复现核查与实验局限](algorithms/PAPER_REPRODUCTION.md)
- [本组算法代码与依赖文件](algorithms/)
- [DTCWT–FrCT 方法配置](public/methods/group_53_a053_audio_watermark.json)
- [批量实验入口](algorithms/run_experiments.py)
- [MPI 实验入口](algorithms/src/mpi_watermark.py)
- [五首曲目的逐曲目结果](algorithms/results/five_music_results.csv)
- [华为云 MPI 重复计时](algorithms/results/a053-huawei-mpi-summary.json)
- [盲增益与偏移补偿记录](algorithms/results/a053-blind-compensation.json)
- [论文 36 项条件对照数据](algorithms/results/a053-paper-protocol.json)
- [滤波器与能量定义对照数据](algorithms/results/a053-paper-interpretations.json)
