# 第N048组-抗变速与变调的音频水印

[提交分支](https://github.com/geyinuo/algorithm_research_frontend/tree/feature/qim-watermark) · [方法配置](public/methods/qim_desync.json) · [样例](public/samples/qim_desync/) · [算法源码 4f1fc58](https://github.com/geyinuo/audio-watermarking-desync/tree/4f1fc582576189cafd8aed2dfca7b5254db5e239) · [下载可运行版 ZIP](https://github.com/geyinuo/audio-watermarking-desync/archive/4f1fc582576189cafd8aed2dfca7b5254db5e239.zip)

给一段 6 秒的旋律嵌入 180 位水印，保存成 WAV 后可以完整读回。升调 10% 后，默认方法读错 55 位，校正后读错 15 位。网页上可以试听两段音频，逐位对照提取结果。

| 成员 | GitHub | 分工 |
| --- | --- | --- |
| 葛伊诺 | [@geyinuo](https://github.com/geyinuo) | 复现水印嵌入和提取算法，改进变速分帧、尾部对齐和变调搜索，部署华为云前端并测试 |
| 李婧瑄 | [@ljx123152](https://github.com/ljx123152) | 实现攻击模拟和批量评测，验证噪声补偿、剪辑对齐和音质，负责前端接入、可视化与部署打包 |

## 论文与实现

原论文为 Donghan Li、Zhe Chen 和 Fuliang Yin 的 [Audio Watermarking Scheme Based on Improved QIM and Residual-Guided Scaling Factor Against Desynchronization Attacks](https://doi.org/10.1109/TASLPRO.2025.3622940)（2025）。论文代码未公开，我们用 Python 实现了改进 QIM 和残差搜索，作为后续对照实验的基线。

## 本地运行

下载页首的 ZIP 并解压。压缩包包含 Python 服务、课程网页和样例，方法 ID 为 `qim_desync`。演示只需 CPU 和 [Python 依赖](https://github.com/geyinuo/audio-watermarking-desync/blob/4f1fc582576189cafd8aed2dfca7b5254db5e239/requirements-web.txt)，无需训练或下载模型权重。

我们在 Windows 上使用 Python 3.12。用 PowerShell 进入含 `requirements-web.txt` 的目录。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
.\.venv\Scripts\python.exe -m webapp --frontend site
```

macOS 或 Linux 使用以下命令。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-web.txt
.venv/bin/python -m webapp --frontend site
```

打开[音频水印工作区](http://127.0.0.1:8765/#/methods/qim_desync)。网页和 `POST /process` 共用端口 8765，按 Ctrl+C 停止服务。

### 第一次提取

1. 选“正常提取”，点“用样例试一试”，再点“开始处理”。默认每秒嵌入 30 位，强度为 0.23，开启置乱。结果应为 0 / 180 位错误。
2. 点“用含水印 WAV 再次提取”，再点“开始处理”，检查保存后的水印能否完整读回。
3. 选“升调 10%”，重新点“用样例试一试”载入参数，再开始处理。对照同一段音频上两种方法的错误位置。

另开终端，在同一目录运行 `.\.venv\Scripts\python.exe verify_demo.py`（macOS / Linux 用 `.venv/bin/python verify_demo.py`）。六个样例和 WAV 回读均通过时，终端显示 `PASS`。

## 样例与实测结果

华为云前端已测试正常提取、白噪声和单段裁剪。下表的六组结果来自本地 0.2.1 版。

六个样例使用本组生成的同一段 [原始旋律](public/samples/qim_desync/input.wav)，嵌入强度为 0.23，开启置乱。可查看 [含水印 WAV](public/samples/qim_desync/watermarked.wav)、[提取图](public/samples/qim_desync/bits.png) 和 [完整报告](public/samples/qim_desync/report.json)。

| 本地样例（每次 180 位） | 默认读错位数 | 校正后读错位数 |
|---|---:|---:|
| 正常提取 | 0 | — |
| [升调 10%](public/samples/qim_desync/pitch.wav) | 55 | 15 |
| [加速 10%](public/samples/qim_desync/tempo.wav) | 30 | 28 |
| [白噪声 15 dB](public/samples/qim_desync/noise.wav) | 97 | 0 |
| [连续裁剪 10%](public/samples/qim_desync/crop.wav) | 88 | 10 |
| [转码、加速、加噪](public/samples/qim_desync/cascade.wav) | 53 | 48 |

裁剪后，按原长对齐的 161 位全部读对，灰色标出的 19 位已缺失。缺失位补零后按全长计分，读错 10 位。

## 换用自己的音频

上传一个 WAV、MP3 或 FLAC 文件，时长 0.5–200 秒，大小不超过 25 MiB，采样率 8–96 kHz，支持单声道和双声道。程序统一转为 44.1 kHz 单声道，输出 PCM16 WAV。峰值过高时会衰减并在报告中记录增益。

|参数|默认|说明|
|---|---|---|
|mode|embed|嵌入并验证，或选 extract 单独提取|
|watermark|空|0 和 1 组成的字符串。留空时嵌入采用固定种子 42 生成水印，单独提取不做匹配判断|
|bps|30|自动确定水印位数时每秒 30 或 40 位|
|bit_count|0|0 表示取文本长度或按速率计算。最高 8000 位，每位至少 128 个采样点|
|strength|0.23|量化强度 0.10–0.60。提取必须保持相同设置|
|scramble|开启|置乱与异或。提取时保持相同设置|
|attack|none|嵌入后可选加速 10%、升调 10%、15 dB 白噪声、随机连续删除 10% 或组合测试（MP3 转 AAC 后加速并加噪）。切换单独提取后自动关闭测试|

单独提取时沿用嵌入参数。变速或裁剪后填入原始水印位数。提供参考水印后，页面才会计算误码率。

结果区可下载含水印 WAV、处理后的音频、逐位对照图、CSV 和 JSON。取消等待后，服务端会继续计算。结果暂存于内存，最长保留 15 分钟，达到 64 组或 128 MiB 时优先清理旧结果。

## 复现结果与限制

嵌入时，我们用低频 DCT 系数的范数计算量化步长，在中频写入水印。变速后，固定帧长的取整误差会逐帧累积。我们先扣除没有嵌入水印的尾段，再逐帧计算边界。变调后，接收端联合估计频带和量化步长，再校正局部帧偏移。

[多时长实验](https://github.com/geyinuo/audio-watermarking-desync/blob/27cf2d506e83f5e696a5ed17278cba4964e949e7/docs/reproduction_20261221/README.md)使用六首 FMA 录音，每档速率各三首。每首截取 10、30、60、120 秒，由 MATLAB 生成变速和变调音频。提取时已知干扰类型和嵌入参数。

| 40 bps 平均误码率 | 本组基线 | 改进后 | 论文表 III 参考值 |
| --- | ---: | ---: | ---: |
| 变速 | 25.27% | 9.92% | 1.99% |
| 变调 | 10.72% | 8.24% | 3.22% |

两项误码率仍高于论文参考值。降低嵌入强度能改善音质，但受干扰后读错的位数也随之增加。

在 15 dB 白噪声下，开启高频估噪补偿后，平均误码率从 20.49% 降至 0.07%。144 对测试中有 102 对改善，42 对持平。详细数据见[噪声与两段剪辑](https://github.com/geyinuo/audio-watermarking-desync/blob/27cf2d506e83f5e696a5ed17278cba4964e949e7/docs/partner_20261220/round2.md)、[八首音乐的组合转码测试](https://github.com/geyinuo/audio-watermarking-desync/blob/27cf2d506e83f5e696a5ed17278cba4964e949e7/docs/combined.md) 和 [接收端复验](https://github.com/geyinuo/audio-watermarking-desync/blob/27cf2d506e83f5e696a5ed17278cba4964e949e7/docs/receiver_tasks_20261220/README.md)。

## 从源码构建前端

修改网页时使用本仓库的 `feature/qim-watermark` 分支。我们用 Windows、Node.js 24、npm 11 和 Python 3.12 测试。下面的 PowerShell 命令从空目录开始，最后一步让 Python 服务加载刚构建的网页。

```powershell
git clone --branch feature/qim-watermark https://github.com/geyinuo/algorithm_research_frontend.git
git clone https://github.com/geyinuo/audio-watermarking-desync.git
git -C audio-watermarking-desync checkout --detach 4f1fc582576189cafd8aed2dfca7b5254db5e239
Set-Location algorithm_research_frontend
npm install
npm test
npm run build
$dist = (Resolve-Path ./dist).Path
Set-Location ../audio-watermarking-desync
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
.\.venv\Scripts\python.exe -m webapp --frontend $dist
```

我们在[课程平台 bc0f399](https://github.com/lym-lab/algorithm_research_frontend/tree/bc0f399) 的[方法索引](public/methods/index.json)中追加 `qim_desync.json`。[工作区](src/components/Workbench.jsx)为本方法加载[水印结果组件](src/components/QimSummary.jsx)，读取服务返回的 JSON，提供逐位对照、CSV 导出和 WAV 回读。

[前端测试](tests/) 8 项、后端测试 104 项均通过，`npm run build` 构建成功。首次变速或变调需要额外加载音频库。

## 运行与接入文档

[网页与接口](https://github.com/geyinuo/audio-watermarking-desync/blob/4f1fc582576189cafd8aed2dfca7b5254db5e239/docs/web_demo.md) · [云端部署](https://github.com/geyinuo/audio-watermarking-desync/blob/4f1fc582576189cafd8aed2dfca7b5254db5e239/docs/cloud.md) · [实验工具](https://github.com/geyinuo/audio-watermarking-desync/blob/4f1fc582576189cafd8aed2dfca7b5254db5e239/docs/tooling.md) · [算法仓库首页](https://github.com/geyinuo/audio-watermarking-desync/tree/4f1fc582576189cafd8aed2dfca7b5254db5e239)

## 课程平台文档

[平台使用说明](docs/使用说明.md) · [算法接入规范](docs/算法接入规范.md) · [接入自查清单](docs/接入自查清单.md) · [提交指南](docs/算法提交指南.md) · [贡献指南](CONTRIBUTING.md)
