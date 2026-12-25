# Robust audio watermarking using adaptive embedding in intrinsic modes

本项目在 20 秒 WAV 中写入二值水印，保存音频后用新进程盲提取。建议先用内置音符跑一次，再将含水印 WAV 单独上传。两种原式对照保留了复现中观察到的高误码，正常演示请选择工程版。

| 项目 | 内容 |
| --- | --- |
| 课程组号 | N059 |
| 登记题目 | Robust audio watermarking using adaptive embedding in intrinsic modes |
| 组员一 | 张昊天（@wum7229-prog），全部 |
| 本组 Fork | [打开本组提交分支](https://github.com/wum7229-prog/algorithm_research_frontend/tree/if_audio_submission) |
| 提交分支 | `if_audio_submission` |
| 方法配置 | [标准入口 if_audio_watermark](public/methods/if_audio_watermark.json) 和 [自选入口 if_audio_custom](public/methods/if_audio_custom.json) |
| 算法源码 | [algorithms/if_audio_watermark](algorithms/if_audio_watermark/) |

**权重与外部依赖**　本方法基于迭代滤波、预测、量化及信号检测，无训练过程，无模型权重。无需百度网盘链接、GPU、CUDA、第三方密钥或在线推理服务。验证样例使用随仓库分发的合成音频和黑白音符，不需要下载音乐库。

## 快速运行

在完整仓库的根目录执行。Windows 验证环境为 x86_64、Python 3.11.9、NumPy 2.4.6、SciPy 1.17.1、Pillow 12.2.0、Node.js 24.24.0。依赖版本见 [requirements.txt](algorithms/if_audio_watermark/requirements.txt) 和 [package.json](package.json)。安装依赖时需要联网，安装后数据留在本机。

### 终端一　算法服务

Windows PowerShell 可直接指定虚拟环境解释器，无需更改执行策略。若系统没有 `py` 启动器，可将首行改成 `python -m venv .venv`，先确认该 Python 为 3.11。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r algorithms/if_audio_watermark/requirements.txt
.\.venv\Scripts\python.exe algorithms/if_audio_watermark/service.py
```

Linux 或 macOS 对应命令如下，桌面系统以 Windows 实测为准。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r algorithms/if_audio_watermark/requirements.txt
.venv/bin/python algorithms/if_audio_watermark/service.py
```

保留终端。打开 [健康检查](http://127.0.0.1:18541/health) 应显示 `{"ok": true}`。两个配置均调用 `http://127.0.0.1:18541/process`。仅支持本机浏览器访问，直接在 GitHub 网页上浏览仓库不会启动接口。

### 终端二　课程前端

```bash
npm install
npm test
npm run build
npm run dev
```

若使用 pnpm，可按提交的 [锁文件](pnpm-lock.yaml) 安装，依次运行 `pnpm install --frozen-lockfile --ignore-scripts`、`pnpm test`、`pnpm run build`、`pnpm run dev`。本机验证使用 pnpm 11.25.0 安装，并运行了与 test、build 相同的 Node 和 Vite 命令。PowerShell 拦截 npm.ps1 时改用 `npm.cmd`。

1. 打开终端提示的网址，通常为 [本机标准入口](http://127.0.0.1:5173/#/methods/if_audio_watermark)。如果端口被占用，在实际网址首页搜索“音频盲水印”。
2. 进入“音频盲水印：迭代滤波与裁剪恢复”，点击“用样例试一试”，确认 128×128 双层工程版、嵌入与提取、`course-demo-2026`，点击“开始处理”。在本机浏览器测试中约需 18 至 22 秒，硬件和输入会影响耗时。
3. 下载输入图、`marked.wav`、`restored.png`、`metrics.json`。选“仅盲提取”，重新上传刚下载的 WAV，保持同一版本和密钥。此时没有参考图，页面只给恢复图与判决模式，不能直接得到 BER 和 NCC。
4. 选择“嵌入后裁去前 6 秒再提取”，重新使用 20 秒原音频。或直接用[已裁剪文件](public/samples/if_audio_watermark/crop.wav)做仅盲提取。
5. [自选图片入口](http://127.0.0.1:5173/#/methods/if_audio_custom)需要手动选择 WAV 和对应尺寸的 PNG。推荐先用 [host.wav](public/samples/if_audio_custom/host.wav) 和 [mark128.png](public/samples/if_audio_custom/mark128.png) 试跑。自选入口中，提取时上传的原图只供恢复结束后评分。

![课程前端实际返回结果](algorithms/if_audio_watermark/results/cases/frontend.png)

## 输入与输出

| 字段 | 选项与限制 |
| --- | --- |
| `audio` | 必填一个 44.1 kHz 单声道 PCM16 WAV，上限 4 MiB。嵌入或非双层提取必须恰好 882,000 点。双层提取接受 13 至 23 秒范围内的部分裁剪、周期删点和特定变速，长度符合也可能无法同步。 |
| `logo` | 仅自选入口必填。单张不透明纯黑白 PNG，64×64 或 128×128，与版本须匹配，上限 1 MiB。灰度过渡或透明背景会被拒绝。 |
| `action` | `roundtrip` 默认，嵌入、独立提取与评分。`extract` 只提取。`crop` 先嵌入再裁前 6 秒，仅双层版。 |
| `codec` | `hybrid128` 默认，双层版。`single64` 单点版。`paper64`、`paper128` 为原式对照。 |
| `key` | 1 至 256 个字符，默认 `course-demo-2026`。两端须完全相同。参数可被记录和下载，请勿输入个人密码。 |
| 输出 | 原图、含水印 WAV、裁剪 WAV 依操作提供，另返回恢复 PNG 和指标 JSON。`reader` 记录判决路径。SNR 单位为 dB，BER 为 0 至 1 的比例，NCC 为二值向量余弦。全黑图使分母为零时 NCC 为 null。 |

服务按课程规范接收 multipart POST，其中 `method_id`、JSON 字符串 `parameters` 和文件字段与方法配置一致。按界面下载结果，临时文件随工作进程退出清理。结果链接保存在内存中，有效期约 15 分钟，超过 64 个文件时淘汰最早文件。停止服务会清空链接。单次只运行一个任务，服务繁忙时返回 429，单个子进程上限 180 秒。取消只停止浏览器等待。结束后在两个终端分别按 Ctrl+C。

## 可复核样例

默认密钥均为 `course-demo-2026`。表中 SNR 均在裁剪前计算。指标来自保存后的 WAV，提取进程不读取原音频或图片。

| 验证 | 输入 | 输出 | 实测 |
| --- | --- | --- | --- |
| 单点 64 | [原音频](public/samples/if_audio_watermark/host.wav) 和 [图](public/samples/if_audio_watermark/mark64.png) | [含水印 WAV](public/samples/if_audio_watermark/marked64.wav) 和 [恢复图](public/samples/if_audio_watermark/restored64.png) | 37.081984 dB，0/4096 位错，NCC 1 |
| 双层 128 | [原音频](public/samples/if_audio_watermark/host.wav) 和 [图](public/samples/if_audio_watermark/mark128.png) | [含水印 WAV](public/samples/if_audio_watermark/marked128.wav) 和 [恢复图](public/samples/if_audio_watermark/restored128.png) | 36.055182 dB，0/16384 位错，NCC 1 |
| 双层裁剪 | [裁前 30% WAV](public/samples/if_audio_watermark/crop.wav) | [恢复图](public/samples/if_audio_watermark/restored128.png) | 0/16384 位错，NCC 1 |
| 原式对照 | 同一合成 WAV 与相应水印 | 运行下方 verify.py 重算 | 64 和 128 分别错 2059、8029 位 |

### 自动验证

在虚拟环境中直接运行以下命令，无需先启动前端和服务。Windows 未激活环境时把 `python` 改成 `.\.venv\Scripts\python.exe`。

```bash
python algorithms/if_audio_watermark/verify.py
python algorithms/if_audio_watermark/audit_results.py
```

- [接口测试](algorithms/if_audio_watermark/verify.py)在临时本地端口发起 HTTP 请求，验证四种算法、盲提取、自选密钥与格式错误。运行可能需要数分钟。工程版的示例需零误码，原式对照核对实际图像与错误数。
- [结果核算](algorithms/if_audio_watermark/audit_results.py)从 CSV、归档恢复图和云端摘要核对主要数据。两条命令各以 `PASS` 结束。前端另有 [2 个本组测试](tests/if_audio.test.js)与原仓库 6 个测试。
- 接口报错时先检查两个终端、端口、音频长度、图像纯色和算法版本。静音、预算不足或导频无法同步时，服务可能拒绝输入。错误密钥可能产生失真图或全黑图。

## 复现范围、实现与来源

| 项目 | 实现与边界 |
| --- | --- |
| 论文流程 | [原式候选与盲判决](algorithms/if_audio_watermark/table7_paper_residue.py)和[独立编解码入口](algorithms/if_audio_watermark/codec.py)。增益校准、选点、取整、阈值和密钥映射是本地约定。未得到原作者音源、完整配置或等价盲读结果。 |
| 单点工程版 | [选点与邻点预测](algorithms/if_audio_watermark/single_point.py)。60 首替代曲目无攻击均零误码，平均 37.9722 dB。强滤波或位置变化会破坏预测。 |
| 双层工程版 | [完整层与校验](algorithms/if_audio_watermark/table7_if_layers.py)、[频域粗图](algorithms/if_audio_watermark/table7_layers.py)、[同步接收](algorithms/if_audio_watermark/table8_reader.py)。受扰后可能退回 16×16 粗图，无法保留任意细节。60 首中 58 首可在预算内嵌入。 |
| 前端与云端 | [本地接口](algorithms/if_audio_watermark/service.py)使用课程前端。另有华为云 EulerOS 3.0、Python 3.11.6 的双层离线服务历史验证。当前仓库不依赖在线云主机，未提供公网服务。 |
| 扩展实验 | [逐项记录、恢复图与云端摘要](algorithms/if_audio_watermark/results/README.md)。归档包括不同版本的低频编码、同步补偿、MP3 实验，未将历史批量攻击工具全部做成网页功能。未组织百人试听。 |

- 论文为 Mushtaq、Mehraj、Parah（2025）[Robust audio watermarking using adaptive embedding in intrinsic modes](https://doi.org/10.1007/s10772-025-10196-y)。本项目依据论文自行实现，工程增强单独标明。
- 平台基于 [lym-lab/algorithm_research_frontend 版本 bc0f399](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f3995608f42b1b225e087f8062287e32376b7)，保留原前端与演示。见[课程接入规范](docs/算法接入规范.md)和[课程提交指南](docs/算法提交指南.md)。
- 批量测试使用 [FMA](https://github.com/mdeff/fma) 的替代曲目。[曲目及许可记录](algorithms/if_audio_watermark/results/tracks.json)保留曲目编号、作者和许可信息，仓库未分发这些音频。NumPy 和 SciPy 按 BSD 许可使用，Pillow 遵守其 MIT-CMU 许可，前端第三方包沿用各自许可。
