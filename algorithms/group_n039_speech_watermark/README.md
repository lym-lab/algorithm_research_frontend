# 第 N039 组：基于 DCT-DWT-SVD 与混沌选帧的鲁棒语音数字水印

## 小组与项目

| 信息 | 内容 |
| --- | --- |
| 组号 | 第 N039 组 |
| 选题名称 | 基于 DCT-DWT-SVD 与混沌选帧的鲁棒语音数字水印 |
| 成员 | 李乐易（学号：1120242264，单人完成） |
| 方法 ID | `group_n039_speech_watermark` |
| 算法源码仓库 | [LiLeyi/SpeechWatermarking](https://github.com/LiLeyi/SpeechWatermarking) |
| 在线演示 | [http://122.9.46.158/](http://122.9.46.158/) |

本项目实现了一套面向语音信号的数字水印系统。系统先使用 DCT 压缩秘密语音，再使用混沌映射选择载体帧，并在载体音频的 DWT 近似系数中通过 SVD 修改奇异值嵌入秘密信息。系统支持无攻击恢复以及 AWGN、低通滤波、重新量化、重采样、幅度缩放和 MP3 压缩等攻击实验。

## 论文与代码来源

- 论文：Kasetty Praveen Kumar, Aniruddha Kanhe, “Secured Speech Watermarking with DCT Compression and Chaotic Embedding Using DWT and SVD”, *Arabian Journal for Science and Engineering*, 2022。
- 论文 DOI：[10.1007/s13369-021-06431-8](https://doi.org/10.1007/s13369-021-06431-8)。
- 论文 PDF：[s13369-021-06431-8.pdf](s13369-021-06431-8.pdf)。
- 本组源码：[SpeechWatermarking](https://github.com/LiLeyi/SpeechWatermarking)，当前实现提交：[154f0fd](https://github.com/LiLeyi/SpeechWatermarking/commit/154f0fd)。
- 主要组件：NumPy、SciPy、PyWavelets、Matplotlib、FastAPI、React、Vite、FFmpeg、PESQ 和 EAQUAL。

## 实现内容

| 功能 | 实现位置与验证方式 |
| --- | --- |
| 秘密语音 DCT 压缩 | `reproduce_paper.py` 的 `compress_secret()`；保留每帧 72 个系数 |
| Logistic 混沌选帧 | `logistic_locations()`；初值 `y0=0.052`，参数 `r=3.95` |
| Tent、Sine 和固定种子随机选帧对比 | `tent_locations()`、`sine_locations()`、`random_locations()` |
| 载体音频二级 Haar DWT | `embed()` 与 `extract()` |
| SVD 奇异值嵌入与提取 | `embed()`、`extract()` |
| 攻击实验 | `batch_reproduce.py` 与 `backend/main.py` |
| SNR、NCC、PESQ、ODG 指标 | `reproduce_paper.py`；ODG 使用 EAQUAL |
| 加密、解密和实验网页 | `frontend/` 与 `backend/` |
| 音频格式自动转换 | 后端使用 FFmpeg 转换为单声道 PCM WAV |
| 平台标准 HTTP 适配接口 | 已有 `/api/encrypt`、`/api/decrypt`、`/api/experiment` |

## 输入、输出与参数

### 输入

| 输入字段 | 类型 | 必填 | 限制与说明 |
| --- | --- | --- | --- |
| `secret_audio` | 音频 | 是 | 秘密语音；算法内部转换为单声道 8 kHz PCM WAV |
| `cover_audio` | 音频 | 是 | 载体语音；算法内部转换为单声道 48 kHz PCM WAV |

支持 WAV、OGG、MP3、M4A 等常见格式。上传后由 FFmpeg 自动完成采样率、声道和 PCM 格式转换。

### 实验参数

| 参数 | 类型 | 取值 | 作用 |
| --- | --- | --- | --- |
| `attack` | 选择项 | `NoAttack`、`AS`、`AWGN`、`LPF`、`RQ`、`RS`、`MP3` | 选择攻击方式 |
| `strength` | 数值 | `0` 到 `1` | 网页实验中的攻击强度；AWGN 下约对应 40 dB 到 10 dB 的噪声信噪比 |
| `map_name` | 选择项 | `logistic`、`tent`、`sine`、`random` | 选择载体帧选取方法 |

### 输出

| 输出 | 类型 | 含义 |
| --- | --- | --- |
| `watermarked.wav` | 音频 | 嵌入水印后的载体音频 |
| `recovered_secret.wav` | 音频 | 提取并重建后的秘密语音 |
| `attacked_watermarked.wav` | 音频 | 经过指定攻击后的载体音频 |
| `direct_attacked_secret.wav` | 音频 | 直接对秘密语音施加攻击的对照结果 |
| `key.npz` | 文件 | 解密和提取所需的辅助密钥信息 |
| `metrics.json` | JSON | SNR、NCC、PESQ、ODG 等指标 |

## 环境与安装

已验证环境：Windows 11、Ubuntu 22.04、Python 3.12、Node.js 22；CPU 运行，无需 GPU。FFmpeg 用于格式转换和 MP3 攻击。

在项目根目录安装 Python 环境：

```powershell
uv sync
```

如需手动创建虚拟环境：

```powershell
uv venv .venv --python 3.12
uv sync
```

安装前端依赖：

```powershell
cd frontend
npm install
cd ..
```

## 启动与运行

### 启动后端

```powershell
uv run uvicorn backend.main:app --reload --port 8000
```

健康检查地址：`http://127.0.0.1:8000/api/health`；接口文档：`http://127.0.0.1:8000/docs`。

### 启动前端

另开终端：

```powershell
cd frontend
npm run dev
```

浏览器打开 Vite 输出的地址，即可使用加密、解密和实验三个模块。

### 单个实验脚本

```powershell
uv run python reproduce_paper.py `
  --secret data/NOIZEUS/NOIZEUS/clean_noizeus/wav/sp01.wav `
  --cover data/USAC/Chorus.wav `
  --out result/results_sp01
```

### 批量实验

```powershell
uv run python batch_reproduce.py --map logistic --out result/batch_results
uv run python visualize_batch_results.py --input result/batch_results/results.csv
```

四种选帧方法可以分别运行：

```powershell
uv run python batch_reproduce.py --map tent --out result/batch_results_tent
uv run python batch_reproduce.py --map sine --out result/batch_results_sine
uv run python batch_reproduce.py --map random --out result/batch_results_random
uv run python compare_mapping_results.py
```

## 样例与实验结果

单个样例结果位于 [`result/results_sp01_improved/`](result/results_sp01_improved/)，批量结果位于 [`result/batch_results/`](result/batch_results/)，四种映射方法的综合对比位于 [`result/mapping_comparison/`](result/mapping_comparison/)。结果说明见 [`result/README.md`](result/README.md)。

Logistic 150 组批量实验的主要结果：

| 指标 | 平均值 |
| --- | ---: |
| 载体 SNR | 45.69 dB |
| 无攻击 NCC | 0.9962 |
| AWGN NCC | 0.9738 |
| LPF NCC | 0.9962 |
| RQ NCC | 0.9957 |
| RS NCC | 0.9941 |
| MP3 NCC | 0.9950 |
| 无攻击 PESQ | 4.3807 |

详细实验分析见 [`docs/08_结果分析与论文差异.md`](docs/08_结果分析与论文差异.md)。

## 验证与已知限制

已完成无攻击、AWGN、低通滤波、重新量化、重采样、幅度缩放和 MP3 攻击验证，并计算载体 SNR、秘密语音 NCC、PESQ 和 ODG；同时完成了四种选帧方法对比及错误初值、错误辅助矩阵等安全性测试。

已知限制：

1. 论文没有公开完整源代码，SVD 矩阵中 72 个系数的具体排布、DWT 边界模式和归一化细节存在工程复现假设。
2. 当前项目的批量结果与论文在 ODG、攻击后 NCC/PESQ 上不能保证逐项一致；结果差异及原因见结果分析文档。
3. 当前 `SpeechWatermarking` 仓库是算法源码和独立网页平台。提交到算法研究平台时，还需要在平台 Fork 中添加方法 JSON、样例目录、索引条目以及符合平台规范的 HTTP 适配接口。
4. `backend/runtime/`、上传文件和临时音频不应提交到 Git 仓库。

## 项目结构与附加文档

```text
reproduce_paper.py       核心算法与单组实验
batch_reproduce.py       批量实验
backend/                 FastAPI 后端与算法接口
frontend/                React + Vite 网页前端
docs/                    论文原理、实现过程和结果分析
result/                  批量结果、图表和结果说明
tools/eaqual/            EAQUAL 相关文件
pyproject.toml           uv/Python 依赖配置
uv.lock                 依赖锁定文件
```

- [项目原理总览](docs/README.md)
- [核心数学原理](docs/03_核心数学原理.md)
- [代码实现详解](docs/05_代码实现详解.md)
- [实验设计与评价指标](docs/06_实验设计与评价指标.md)
- [结果分析与论文差异](docs/08_结果分析与论文差异.md)
- [结果目录说明](result/README.md)
- [后端说明](backend/README.md)
- [前端说明](frontend/README.md)
