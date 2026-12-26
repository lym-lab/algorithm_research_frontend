# 第N037组 · 基于萤火虫算法的频域音频水印复现与分析

一段语音加上水印后，听起来有多大变化？经过压缩、加噪或重采样后，还能读回多少位？我们复现了 Pai 等人提出的频域音频水印方法，用萤火虫算法选择嵌入强度，并在四个数据集上比较音质与水印恢复效果。

在网页中上传一段语音，或直接使用 3 秒样例，即可试听带水印的音频、对照嵌入前后的 150 位图案，并下载每代优化记录。完整的鲁棒性实验与假阳性分析见复现报告。

[启动与运行](#启动与运行) · [方法配置](public/methods/group_n037_firefly_audio.json) · [算法源码](algorithms/group_n037_firefly_audio/) · [完整复现报告](docs/firefly/FINAL_REPORT.md) · [五种子实验数据](docs/firefly/summary_5seeds.csv)

![本机实际处理结果，展示带水印语音、原始与提取图案及 JSON 下载入口](docs/firefly/figures/platform_result.png)

## 小组与项目

| 项目 | 内容 |
|---|---|
| 组号 | 第N037组 |
| 选题论文 | [Robust Frequency Domain Audio Watermarking based on Firefly Algorithm](https://doi.org/10.1007/s00034-026-03703-2)（2026） |
| 研究方向 | 音频后置水印 |
| 分类与方法 ID | 内容水印 · `group_n037_firefly_audio` |
| 本组 Fork 与提交分支 | [cl0ud1ng/algorithm_research_frontend](https://github.com/cl0ud1ng/algorithm_research_frontend) · [`group_n037_submission`](https://github.com/cl0ud1ng/algorithm_research_frontend/tree/group_n037_submission) |

### 成员与分工

| 姓名 | GitHub 用户名 | 主要工作 | 工作量占比 |
|---|---|---|---:|
| 朱啸闻 | [@cl0ud1ng](https://github.com/cl0ud1ng) | 复现语音分帧、DCT-DHT-SVD 水印嵌入与提取及 BCH 纠错流程，实现萤火虫强度搜索。对比自动优化与固定 21 dB 两种方案，分析嵌入强度对音质的影响。 | 50% |
| 黄宇博 | [@hyb1672](https://github.com/hyb1672) | 整理四个数据集的评测样本，完成五个随机种子的鲁棒性实验，分析帧位置变化与误码率的关系。封装 Python 接口，接入课程前端并验证样例。 | 50% |

两人共同研读论文、设计假阳性对照实验，交叉核对实验数据，完成复现报告和课堂汇报。

## 论文与代码来源

- Anirudh D. Pai、Aniruddha Kanhe、Suresh Balanethiram、Lakshmi Sutha Kumar，[*Robust Frequency Domain Audio Watermarking based on Firefly Algorithm*](https://doi.org/10.1007/s00034-026-03703-2)，*Circuits, Systems, and Signal Processing*，2026。
- 本组根据论文公式独立实现。基线为本组初版复现，未使用论文作者的代码或模型权重。课程版本取自本组研究实现的提交 `2ec425c9614e8c51cceee0859ad37b50b12a9690`。[本目录的代码](algorithms/group_n037_firefly_audio/fireflywm/)已包含运行语音方法所需的实现。[水印](algorithms/group_n037_firefly_audio/assets/watermark.txt)按论文图 4 重建为 15 列、10 行。
- 平台源自 [lym-lab/algorithm_research_frontend @ bc0f399](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7)，沿用原前端及两种基础样例。新增的方法通过[目录索引](public/methods/index.json)和 HTTP 接口接入。
- 平台依赖见 [package.json](package.json)。React、React DOM、Vite 采用 MIT 许可，Lucide React 采用 ISC 许可并保留其上游许可说明。Python 使用 Flask、NumPy、SciPy（BSD 系列）和 Pillow（HPND）。第三方包的许可与附带组件声明以各发行包内的 LICENSE 文件为准。完整语料、StirMark 程序与论文 PDF 均未随本版本分发。

## 本组实现内容

| 部分 | 实现与验证 |
|---|---|
| 信号处理 | [DCT-DHT](algorithms/group_n037_firefly_audio/fireflywm/transforms.py)、[BCH(511,175)](algorithms/group_n037_firefly_audio/fireflywm/bch.py)、[筛帧、SVD 嵌入与提取](algorithms/group_n037_firefly_audio/fireflywm/watermark.py)。[核心测试](algorithms/group_n037_firefly_audio/tests/test_core.py)检查变换可逆性与纠错边界。 |
| 语音优化 | [萤火虫搜索](algorithms/group_n037_firefly_audio/fireflywm/speech.py)使用 10 个个体、20 代，强度范围为 0.0001–0.1。初版使用原声和噪声校准，改进版另加高通、重量化、抖动、回声。网页每次重新搜索，使用帧位置存储模式校准。 |
| 平台适配 | [HTTP 服务](algorithms/group_n037_firefly_audio/server.py)和[处理流程](algorithms/group_n037_firefly_audio/fireflywm/pipeline.py)检查上传内容，在内存中写入并重新解码输出 WAV，再计算指标。[接口测试](algorithms/group_n037_firefly_audio/tests/test_adapter.py)覆盖错误输入、结果隔离、过期和音频分段读取。 |
| 离线研究 | [报告](docs/firefly/FINAL_REPORT.md)涵盖四个语料库、五种子实验和固定 21 dB 对照。网页只运行单段语音的嵌入与无攻击回读。未在网页中提供音乐、批量评测、第三方算法对比或任意密钥上传。 |

## 输入、输出与参数

| 字段 | 格式与默认值 | 用途 |
|---|---|---|
| `input_file` | 必填，单个单声道整数 PCM WAV，8 或 16 kHz，8/16/24/32 位，≤ 4 MiB 且 ≤ 30 秒 | 选择含清晰语音的片段。至少需要 43 个通过能量、过零次数筛选的子帧。 |
| `seed` | 必填整数，0–2147483647，默认 37032 | 控制种群初始化与校准扰动。不同种子可能收敛到相同强度。 |
| `selection` | 必填，默认 `stored`，也可选择 `reselect` | 前者沿用嵌入时保存的帧位置，后者从输出音频重新选帧。该参数只影响最后的验证。 |

| 下载项 | 说明 |
|---|---|
| `watermarked.wav` | 与输入采样率、时长相同的单声道 32 位浮点 WAV，保留微小嵌入变化。若要再次上传，需要先转为整数 PCM。 |
| `watermark.png` | 左侧为原始图案，右侧为实际恢复图案。红色标出有差异的位。 |
| `report.json` | 包含强度 α、信噪比 SNR（dB）、误码率 BER（%）、归一化相关系数 NC、BCH 状态、水印位与 20 代搜索记录。 |
| 页面参数记录 | 由平台生成，记录方法、参数和输入文件名，可用于复现实验。 |

## 环境与安装

已在 macOS 26.6.2、Apple Silicon（arm64）、Python 3.12.13、Node.js 24.14.0、npm 11.9.0 和 Chrome 上验证。使用 CPU，无需 GPU、CUDA、模型权重、FFmpeg、语料下载或外部服务。演示用的依赖版本见 [requirements.txt](algorithms/group_n037_firefly_audio/requirements.txt)。平台建议 Node.js 22 或更新的 LTS 版本。

在仓库根目录执行一次安装。以下命令适用于 macOS / Linux，需已安装 Python 3.12 和 Node.js。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r algorithms/group_n037_firefly_audio/requirements.txt
npm install
```

## 启动与运行

在仓库根目录运行[启动脚本](scripts/start_firefly.py)，同时启动前后端。按 Ctrl+C 可停止两个服务。

```bash
.venv/bin/python scripts/start_firefly.py
```

1. 打开[本机方法页](http://127.0.0.1:5173/#/methods/group_n037_firefly_audio)，也可以在“方法集合”搜索“萤火虫”。
2. 点击“用样例试一试”，保留种子 37032 和“沿用嵌入时的帧位置”，点击“开始处理”。
3. 试听结果，比较图案，再下载 WAV、PNG、指标报告及参数记录。换用自己的语音时可切换“从输出音频重新选帧”比较结果。

需要单独调试时，将下面两条命令分别放在两个终端执行，替代上面的启动脚本。

```bash
.venv/bin/python algorithms/group_n037_firefly_audio/server.py
npm run dev -- --port 5173 --strictPort
```

[服务状态](http://127.0.0.1:8000/health)应返回 `status=ok`。页面按[配置](public/methods/group_n037_firefly_audio.json)的 `adapter.endpoint` 向 `http://127.0.0.1:8000/process` 同步 POST 表单。文件字段为 `input_file`，另含 `method_id` 和 JSON 字符串 `parameters`。响应的 `artifacts` 地址相对于后端解析。跨域允许本机的 5173、4173 和 8000 端口（localhost 或 127.0.0.1）。若修改端口，需同步修改服务和方法配置。

不启动网页也可以使用[离线命令](algorithms/group_n037_firefly_audio/fireflywm/cli.py)，每次写入新目录以免覆盖结果。

```bash
cd algorithms/group_n037_firefly_audio
../../.venv/bin/python -m fireflywm.cli ../../public/samples/group_n037_firefly_audio/input.wav ../../outputs/demo --seed 37032 --selection stored
cd ../..
```

## 样例与实际结果

| 输入 | 实际输出 | 参数与本机观测 |
|---|---|---|
| [3 秒合成信号](public/samples/group_n037_firefly_audio/input.wav) | [音频](public/samples/group_n037_firefly_audio/output.wav) · [图案](public/samples/group_n037_firefly_audio/watermark.png) · [指标](public/samples/group_n037_firefly_audio/report.json) | 16 kHz，37032，stored。α = 0.0001，SNR = 81.58 dB，BER = 0%，NC = 1.000，恢复 150/150 位。 |

输入由[本组合成脚本](algorithms/group_n037_firefly_audio/make_input.py)生成，不含真人录音。48,000 个采样点中有 672 个改变，两段音频的听感接近。不同线性代数库执行 SVD 时可能得到略有差别的数值。

**解释结果时请注意假阳性。** 提取过程使用了本次嵌入产生的辅助信息。在未加水印的原声上也可能恢复同一图案。仅凭低 BER 或图案一致无法证明音频所有权，详见[报告第 6 节](docs/firefly/FINAL_REPORT.md)。

## 验证与已知限制

从根目录运行以下命令。最后一条[实时联调检查](scripts/check_firefly.mjs)需要前后端都已启动。

```bash
.venv/bin/python -m unittest discover -s algorithms/group_n037_firefly_audio/tests -v
npm test
npm run build
node scripts/check_firefly.mjs
```

- 已通过 11 项 Python 测试、8 项前端测试（含[本组配置测试](tests/firefly.test.js)）和生产构建。实际浏览器验证了方法搜索、刷新、参数检查、另传 8 kHz 录音、重新选帧、错误文件、播放和下载。测试视口宽度为 1440 和 390 像素。
- 示例在本机服务启动后约需 0.1 秒，实际耗时取决于输入时长和设备。服务仅监听本机，同时处理两个请求，超出后提示重试。取消等待不会终止已开始的计算。
- 上传文件与检测参数不写入项目目录。服务只在内存保留最近 16 次输出，链接最多有效 15 分钟，缓存满时较早的结果会提前清理。重启服务清空结果。浏览器下载和离线输出由使用者自行保留。
- 仅提供本机演示，访问时需在浏览器所在电脑启动服务。服务未启动、音频格式不符、静音或有效帧不足时，页面会显示错误提示。

## 附加文档

[论文复现与分析](docs/firefly/FINAL_REPORT.md) · [五种子统计 CSV](docs/firefly/summary_5seeds.csv) · [运行截图](docs/firefly/figures/platform_result.png) · [平台使用说明](docs/使用说明.md) · [接入规范](docs/算法接入规范.md) · [提交指南](docs/算法提交指南.md) · [接入自查](docs/接入自查清单.md) · [小组 README 模板](docs/小组README模板.md) · [贡献指南](CONTRIBUTING.md)
