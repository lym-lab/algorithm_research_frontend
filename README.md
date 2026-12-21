# 第 N039 组：基于 DCT-DWT-SVD 与混沌选帧的鲁棒语音数字水印

## 1. 小组与项目

| 信息 | 内容 |
| --- | --- |
| 组号 | 第 N039 组 |
| 选题名称 | 基于 DCT-DWT-SVD 与混沌选帧的鲁棒语音数字水印 |
| 成员 | 李乐易（学号：1120242264，单人完成） |
| 方法 ID | `group_n039_speech_watermark` |
| 提交分支 | `group_n039_submission` |
| 算法源码 | [`algorithms/group_n039_speech_watermark/`](algorithms/group_n039_speech_watermark/) |
| 在线接口 | `http://122.9.46.158:8000/api/platform/process` |

本组实现了一套面向语音信号的鲁棒数字水印系统。秘密语音先通过 DCT 压缩，载体音频通过混沌映射选择帧，并在二级 Haar DWT 的近似系数中使用 SVD 嵌入秘密信息。平台页面支持上传秘密语音和载体语音、选择攻击方式和强度，并播放攻击后的载体音频和恢复后的秘密语音。

## 2. 论文与代码来源

- 论文：Kasetty Praveen Kumar, Aniruddha Kanhe, “Secured Speech Watermarking with DCT Compression and Chaotic Embedding Using DWT and SVD”, *Arabian Journal for Science and Engineering*, 2022。
- DOI：[10.1007/s13369-021-06431-8](https://doi.org/10.1007/s13369-021-06431-8)。
- 论文文件：[`s13369-021-06431-8.pdf`](algorithms/group_n039_speech_watermark/s13369-021-06431-8.pdf)。
- 独立算法仓库：[LiLeyi/SpeechWatermarking](https://github.com/LiLeyi/SpeechWatermarking)。
- 对应源码版本：[154f0fd](https://github.com/LiLeyi/SpeechWatermarking/commit/154f0fd)。

## 3. 本组实现内容

| 功能 | 状态 | 位置 |
| --- | --- | --- |
| DCT 秘密语音压缩 | 已完成 | `algorithms/group_n039_speech_watermark/reproduce_paper.py` |
| Logistic 混沌选帧 | 已完成 | `logistic_locations()` |
| Tent、Sine、固定种子随机选帧 | 已完成 | `tent_locations()`、`sine_locations()`、`random_locations()` |
| 二级 Haar DWT | 已完成 | `embed()`、`extract()` |
| SVD 嵌入与提取 | 已完成 | `embed()`、`extract()` |
| 攻击实验 | 已完成 | `batch_reproduce.py`、`backend/main.py` |
| NCC、SNR、PESQ、ODG | 已完成 | `reproduce_paper.py` |
| 平台 HTTP 适配 | 已完成 | `backend/main.py` 的 `/api/platform/process` |

## 4. 输入、参数与输出

### 输入

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `secret_audio` | 音频 | 是 | 秘密语音，内部转换为单声道 8 kHz PCM WAV |
| `cover_audio` | 音频 | 是 | 载体语音，内部转换为单声道 48 kHz PCM WAV |

支持 WAV、OGG、MP3、M4A 等常见音频格式。服务端使用 FFmpeg 自动完成格式转换。

### 参数

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `attack` | 选择项 | `NoAttack` | `AS`、`AWGN`、`LPF`、`RQ`、`RS`、`MP3` 或无攻击 |
| `strength` | 数值 | `0.5` | 攻击强度，范围 `0` 到 `1`；MP3 使用 128 kbps |
| `map_name` | 选择项 | `logistic` | `logistic`、`tent`、`sine` 或 `random` |

### 输出

- `watermarked.wav`：嵌入水印后的载体音频。
- `attacked_watermarked.wav`：攻击后的载体音频。
- `recovered_secret.wav`：攻击后提取并恢复的秘密语音。
- `direct_attacked_secret.wav`：直接攻击秘密语音的对照音频。
- `metrics.json`：载体 SNR、ODG、恢复 NCC、PESQ 等指标。

## 5. 环境与安装

平台前端需要 Node.js 22 或更新的 LTS 版本；算法服务需要 Python 3.12、uv 和 FFmpeg。CPU 即可运行，无需 GPU。

在仓库根目录安装并启动平台前端：

```bash
npm install
npm run dev
```

在另一个终端启动算法服务：

```bash
cd algorithms/group_n039_speech_watermark
uv sync
uv run uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

然后打开 Vite 输出的地址，在“方法集合”中搜索“DCT-DWT-SVD 鲁棒语音数字水印”。

## 6. 第一次运行

1. 在方法页面中选择秘密语音：`public/samples/group_n039_speech_watermark/secret.wav`。
2. 选择载体语音：`public/samples/group_n039_speech_watermark/cover.wav`。
3. 设置 `attack=NoAttack`、`strength=0.5`、`map_name=logistic`。
4. 点击开始处理。
5. 播放 `watermarked.wav` 和 `recovered_secret.wav`，下载 `metrics.json` 查看指标。

样例文件位于 [`public/samples/group_n039_speech_watermark/`](public/samples/group_n039_speech_watermark/)，方法配置位于 [`public/methods/group_n039_speech_watermark.json`](public/methods/group_n039_speech_watermark.json)。

## 7. 样例与实验结果

| 样例 | 文件 |
| --- | --- |
| 秘密语音 | [`secret.wav`](public/samples/group_n039_speech_watermark/secret.wav) |
| 载体语音 | [`cover.wav`](public/samples/group_n039_speech_watermark/cover.wav) |
| 水印载体 | [`watermarked.wav`](public/samples/group_n039_speech_watermark/watermarked.wav) |
| 恢复秘密语音 | [`recovered_secret.wav`](public/samples/group_n039_speech_watermark/recovered_secret.wav) |
| AWGN 攻击后的载体 | [`attacked_awgn_watermarked.wav`](public/samples/group_n039_speech_watermark/attacked_awgn_watermarked.wav) |
| AWGN 攻击后的恢复语音 | [`recovered_awgn_secret.wav`](public/samples/group_n039_speech_watermark/recovered_awgn_secret.wav) |
| 样例指标 | [`metrics.json`](public/samples/group_n039_speech_watermark/metrics.json) |

Logistic 选帧的 150 组批量实验平均载体 SNR 为 45.69 dB，无攻击 NCC 为 0.9962，AWGN 下 NCC 为 0.9738，无攻击 PESQ 为 4.3807。完整实验结果和图表见算法目录中的 [`result/README.md`](algorithms/group_n039_speech_watermark/result/README.md)。

## 8. 验证与已知限制

已验证无攻击、幅度缩放、AWGN、低通滤波、重新量化、重采样和 MP3 压缩，并计算 SNR、NCC、PESQ 和 ODG。还完成了四种选帧方法对比以及错误初值、错误辅助矩阵等安全性测试。

已知限制：

1. 论文没有公开完整源码，SVD 矩阵中 72 个系数的具体排布、DWT 边界模式和归一化细节存在工程复现假设。
2. 当前复现结果与论文在 ODG、攻击后 NCC/PESQ 上不能保证逐项一致。
3. 服务端会产生运行文件，建议定期清理 `backend/runtime/`。
4. 在线接口当前使用 IP 地址；正式部署时应配置 HTTPS 域名，以避免 HTTPS 前端调用 HTTP 接口时被浏览器拦截。

## 9. 附加文档

- [算法目录说明](algorithms/group_n039_speech_watermark/README.md)
- [论文原理总览](algorithms/group_n039_speech_watermark/docs/README.md)
- [核心数学原理](algorithms/group_n039_speech_watermark/docs/03_核心数学原理.md)
- [代码实现详解](algorithms/group_n039_speech_watermark/docs/05_代码实现详解.md)
- [实验设计与评价指标](algorithms/group_n039_speech_watermark/docs/06_实验设计与评价指标.md)
- [结果分析与论文差异](algorithms/group_n039_speech_watermark/docs/08_结果分析与论文差异.md)
- [平台方法配置](public/methods/group_n039_speech_watermark.json)

## 10. 提交信息

本组应从本仓库的 `group_n039_submission` 分支向 `lym-lab/algorithm_research_frontend:main` 发起一个 Pull Request。

PR 标题：

```text
第N039组-基于DCT-DWT-SVD与混沌选帧的鲁棒语音数字水印
```

PR 提交后保持打开，便于集中查看和反馈。
