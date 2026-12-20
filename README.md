# 第A050组-Integrating the Perceptual PMSQE Loss into DNN-based Speech Watermarking

将一段文字嵌入语音，试听音质变化，再从含水印语音中读回文字。可在提取前加噪、低通滤波或随机置零，观察哪些条件会导致读错。

**[华为云部署与实测](#华为云部署与运行验证) · [在本机运行](#在本机运行) · [原始语音](public/samples/a050_speech_watermark/input.wav) · [含水印语音](public/samples/a050_speech_watermark/watermarked.wav) · [样例报告](public/samples/a050_speech_watermark/report.json) · [实验复现与对照结果](algorithms/a050_speech_watermark/1120240574_刘佳益_A050.md)**

## 项目信息

| 项目 | 内容 |
| --- | --- |
| 组号 | 第A050组 |
| 题号 | A050 |
| 姓名 | 刘佳益 |
| 学号 | 1120240574 |
| GitHub 用户名 | [SGaYb-ljy](https://github.com/SGaYb-ljy) |
| 分工 | 独立完成论文复现、模型训练与评测、演示部署和平台接入 |
| 选题 | Integrating the Perceptual PMSQE Loss into DNN-based Speech Watermarking |
| 方法 ID 与版本 | `a050_speech_watermark` · 1.0.0 |
| 本组仓库与提交分支 | [SGaYb-ljy/algorithm_research_frontend](https://github.com/SGaYb-ljy/algorithm_research_frontend) · `a050_submission` |
| 本组实现 | [算法源码](algorithms/a050_speech_watermark/) · [方法配置](public/methods/a050_speech_watermark.json) · [目录索引](public/methods/index.json) · [样例](public/samples/a050_speech_watermark/) |

## 论文与实现

Pablo Hernández-Manrique、Antonio M. Peinado 和 Angel M. Gomez 在 [IberSPEECH 2024 的论文](https://www.isca-archive.org/iberspeech_2024/hernandezmanrique24_iberspeech.pdf)中研究了如何将 PMSQE 感知损失用于语音水印训练。项目根据论文描述用 PyTorch 实现基线。

| 内容 | 实现与验证 |
| --- | --- |
| 水印写入与读取 | [model.py](algorithms/a050_speech_watermark/model.py) 中的 U-Net 将 512 位消息融入语音频谱，CNN 仅以待测语音为输入。预测完成后再用原始消息计算误码率。 |
| 干扰与训练 | [attacks.py](algorithms/a050_speech_watermark/attacks.py) 实现三种干扰。[train.py](algorithms/a050_speech_watermark/train.py) 采用三阶段训练，用 [LibriSpeech](https://www.openslr.org/12) 子集替换 TIMIT，调整训练轮数和初始权重。首次加入 PMSQE 时，根据首批损失比值确定固定缩放系数，另做未缩放的对照。 |
| 平台接入 | [推理模块](algorithms/a050_speech_watermark/watermark_engine.py) 按下载文件的 PCM16 音频计算指标和回读消息。[HTTP 接口](algorithms/a050_speech_watermark/api.py) 支持网页上传、参数选择、音频预览和报告下载。 |
| 实验评测 | [353 段评测结果](algorithms/a050_speech_watermark/results/results.csv)中，A20 到 A20PQ 的 PESQ 从 3.488 增至 3.755。测试干扰概率 30% 时的 BER 从 1.734% 降至 1.605%，SNR 从 20.55 降至 16.81 dB。每种配置仅训练一次。 |

前端基于[课程平台版本 bc0f399](https://github.com/lym-lab/algorithm_research_frontend/commit/bc0f3995608f42b1b225e087f8062287e32376b7)。训练使用的 [PMSQE](algorithms/a050_speech_watermark/pmsqe.py) 和 [Bark 矩阵](algorithms/a050_speech_watermark/bark_matrix_16k.mat)来自 Asteroid，保留原署名及 [MIT 许可](algorithms/a050_speech_watermark/ASTEROID_LICENSE.txt)。[上游参考版本](https://github.com/asteroid-team/asteroid/tree/fb1c1ba268dad857c65a798a149fb04050cac28b/asteroid/losses)供核对，复现以本分支随附的 16 kHz 实现为准。

## 在本机运行

实测环境为 Windows 11、Intel Core i7-14650HX、Python 3.12.10、PyTorch 2.11.0 CPU、FastAPI 0.168.1、Node.js 24.22.3、npm 10.9.4。推理使用 CPU，单进程、最多 2 个 PyTorch 线程，缓存最近两个模型。无需下载整个语料库。尚未测量最低内存要求。前端需 Node.js 22 或更新的 LTS 版本。

### 1. 准备权重

- [从百度网盘下载 A050-checkpoints-v1.zip](https://pan.baidu.com/s/18B6UGp2KbVusXCmxek4vwg?pwd=kpyx)（约 289 MB，提取码 `kpyx`）。压缩包包含六个模型的权重和校验清单。仅浏览样例和报告时可跳过下载，处理新语音时需要对应模型的权重。
- 将压缩包解压到 `algorithms/a050_speech_watermark/`。解压后应能找到 `algorithms/a050_speech_watermark/checkpoints/A20PQ.pt`。若已在其他地方保存模型，可将环境变量 `WM_CHECKPOINT_DIR` 指向直接包含这些 `.pt` 文件的目录。
- 默认样例只需 `A20PQ.pt`，其余选项需要对应的同名权重。可按 [SHA256SUMS](algorithms/a050_speech_watermark/SHA256SUMS) 逐份校验。压缩包 SHA-256 为 `f5d889337e217a4043b754e6ac9d7738bbb57f4de23367b4427789003fbd7bb9`。

### 2. 安装并启动

以下 Windows PowerShell 命令均从仓库根目录执行。使用新环境时先完成安装。若 `pesq` 需要本地编译，请先装好 C/C++ 编译工具，或在已有对应依赖的环境中运行。[推理依赖](algorithms/a050_speech_watermark/requirements-api.txt)与[训练及 Gradio 依赖](algorithms/a050_speech_watermark/requirements.txt)分开列出。

```powershell
python -m venv algorithms/a050_speech_watermark/.venv
$py = ".\algorithms\a050_speech_watermark\.venv\Scripts\python.exe"
& $py -m pip install -r algorithms/a050_speech_watermark/requirements-api.txt
npm install
npm test
npm run build
& $py algorithms/a050_speech_watermark/api.py
```

服务端从 `dist/` 提供构建后的页面。打开[语音水印方法页](http://127.0.0.1:8016/#/methods/a050_speech_watermark)，[服务检查](http://127.0.0.1:8016/health)应列出已放置的模型名称。按 Ctrl+C 结束服务。修改前端配置或样例后需再次构建并重启服务。

开发时也可先启动 `api.py`，另开终端在根目录运行 `npm run dev`，访问 [Vite 开发入口](http://127.0.0.1:5173/#/methods/a050_speech_watermark)。[方法配置](public/methods/a050_speech_watermark.json)默认连接本机 `http://127.0.0.1:8016/process`。本机接口允许本地 5173、4173、8016 端口的前端访问。独立的 [Gradio 页面](algorithms/a050_speech_watermark/app.py)可在算法目录安装完整依赖、将权重放进 `checkpoints/` 后以 `python app.py` 启动，使用 7860 端口。课程平台无需启动 Gradio。

### 3. 第一次试用

点击「用样例试一试」，保留 `BIT-2026`、`A20PQ` 和「无干扰」，再点「开始处理」。播放含水印语音并下载 WAV 与 JSON。固定音频、文本和模型，只把干扰改为「低通滤波」再处理一次。

## 华为云部署与运行验证

课程平台的 **React 前端和 FastAPI 推理服务均已部署到华为云 ECS**（华北-北京四，2 vCPU、8 GiB 内存，Ubuntu 22.04）。FastAPI 提供网页并通过 `/process` 接收语音和参数。云端 CPU 完成水印嵌入、可选干扰和提取。用户可在浏览器中试听音频，下载 WAV 文件和 JSON 报告。

- **访问方式**　本机浏览器通过 SSH 隧道将 `127.0.0.1:18016` 的请求转发到云服务器。云端未开放公网 HTTP 入口。独立复现可按[本机运行步骤](#在本机运行)使用默认端口 `8016`，无需连接云服务器。
- **部署检查**　云端使用 Python 3.10 和 CPU 版 PyTorch 2.11.0。六个模型权重均通过 [SHA-256 校验](algorithms/a050_speech_watermark/SHA256SUMS)。服务 `bit-speech-green.service` 由 systemd 管理，已设置开机自启，部署时状态为 `active`，推理自检返回 `GREEN_READY`。

云端和本机使用同一段 [10.44 秒样例语音](public/samples/a050_speech_watermark/input.wav)、模型 `A20PQ` 和水印 `BIT-2026`。两端的读错位数一致，嵌入后、施加干扰前的 SNR 为 **19.11 dB**，窄带 PESQ 为 **3.88**。

| 提取前的处理 | 读错的位数 | 合并 BER |
| --- | ---: | ---: |
| 无干扰，提取到 `BIT-2026` | 0 / 512 | 0.00% |
| 4 kHz 低通滤波 | 20 / 512 | 3.91% |

表中 BER 来自单段语音。系统在 5 个完整数据块中重复写入同一条 512 位消息，提取时先对各块的预测分数求平均，再逐位判断。随机干扰及运行环境可能使结果变化。353 个独立片段的测试集结果见[实验说明](algorithms/a050_speech_watermark/1120240574_刘佳益_A050.md)。

<details>
<summary>查看华为云课程前端实测截图 · 无干扰时完整读回 BIT-2026</summary>

![华为云 ECS 上运行的语音水印课程页面，A20PQ 无干扰提取结果为 BIT-2026，512 位全部正确](algorithms/a050_speech_watermark/figs/huawei-cloud-demo.png)

</details>

## 输入、参数及输出

接口使用 `POST multipart/form-data`，文件字段为 `input_file`，`method_id` 固定为 `a050_speech_watermark`。`parameters` 是包含下列三项字符串的 JSON 对象，以 JSON 字符串形式提交。

| 字段 | 默认值 | 限制与含义 |
| --- | --- | --- |
| `input_file` | 必填 | 单个 PCM WAV，最长 30 秒，最短 2.02 秒，最多 12 MiB。单声道或双声道，8–48 kHz，8/16/24/32 位整数采样。解码后转换为 16 kHz 单声道。 |
| `text` | `BIT-2026` | 非空，最多 64 个 UTF-8 字节。中文一般占多个字节。 |
| `model` | `A20PQ` | A0、A0PQ、A10、A10PQ、A20、A20PQ。数字为训练干扰概率百分数，PQ 表示加入缩放后的感知损失。 |
| `attack` | `none` | `none` 无干扰、`noise` 30 dB 高斯噪声、`lowpass` 4 kHz 低通、`drop` 按每 32,193 个采样点置零 1,000 点的比例随机置零。 |

成功后返回 `message` 和 `artifacts`。含水印语音为 `watermarked.wav`，有干扰时额外返回 `attacked.wav`。`report.json` 包含提取文本、分块 BER、合并 BER、错误位数以及干扰前的 SNR 和 PESQ。无法计算的音质项为 `null`。音频可试听和下载，报告可单独打开或下载。

## 验证和已知限制

- [自动测试](tests/a050.test.js)覆盖配置、样例对应关系、平台实际请求、三种干扰、下载和非法输入。基础测试不依赖权重。服务运行时在另一 PowerShell 窗口执行下列命令进行联调。
- 本机已通过前端构建、离线测试及启用真实接口的 10 项测试。在 Edge 中验证了样例载入、重新选文件、无干扰与低通处理、音频加载和两个结果下载。样例在模型已加载时处理约 0.2 秒，首次加载可能更慢。
- 每次请求执行嵌入、可选干扰和回读。当前方法不判断陌生音频是否已有水印。每次只选择一种干扰，低通后可能出现误码或乱码。
- 取消等待会中止网页请求，已经开始的推理可能继续。上传表单在请求处理后关闭。最近 12 次结果在进程内存中最多可访问 15 分钟，后续读写时清理过期项，重启服务清空。需要保留的结果请及时下载。

```powershell
$env:A050_LIVE = "1"
npm test
Remove-Item Env:A050_LIVE
```

## 附加材料

[训练、评测和画图步骤](algorithms/a050_speech_watermark/1120240574_刘佳益_A050.md) · [数据脚本](algorithms/a050_speech_watermark/data.py) · [评测脚本](algorithms/a050_speech_watermark/evaluate.py) · [绘图脚本](algorithms/a050_speech_watermark/plots.py) · [图表目录](algorithms/a050_speech_watermark/figs/) · [平台使用说明](docs/使用说明.md) · [接入规范](docs/算法接入规范.md) · [提交指南](docs/算法提交指南.md) · [接入清单](docs/接入自查清单.md) · [小组模板](docs/小组README模板.md) · [贡献指南](CONTRIBUTING.md)
