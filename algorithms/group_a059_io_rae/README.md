# IO-RAE 语音隐私保护课程项目

## 快速验收

准备 Python 3.12。将仓库下载或克隆到本机，在项目根目录运行。首次运行会建立项目专用的 Python 环境并安装依赖。课程平台接入后的默认依赖包含 NumPy 与 PyAV。

| 操作 | Windows PowerShell | Ubuntu / macOS |
| --- | --- | --- |
| 启动网页 | `py -3.12 run_course.py` | `python3.12 run_course.py` |
| 自动验证网页 | `py -3.12 run_course.py --check` | `python3.12 run_course.py --check` |
| 复核真实语音和 FLAC 实验 | `py -3.12 run_course.py --check --experiments` | `python3.12 run_course.py --check --experiments` |

网页启动后在同一台电脑打开 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。依次载入示例、输入至少 12 个字符的恢复口令、保护音频，再用同一口令恢复。自动验证会检查原音逐字节一致、指定区间保护、拒绝错误口令与篡改，以及在单文件载体中的恢复。出现 `Course checks passed.` 表示所选检查已通过。

基础网页、样例和实验复核使用 CPU。运行时可使用仓库中的数据和预生成结果，首次安装依赖需要联网。若系统只有 `python` 命令，可以用它运行上面的入口，先用 `python --version` 确认版本。端口占用时可加 `--port 18765` 并打开对应地址。网页只监听本机回环地址。

## 英文短语定位

在启动命令或自检命令后加 `--with-asr`，启用 CPU 版 Whisper tiny.en。首次下载约 76 MB。程序固定模型版本并核对模型文件的 SHA-256。

如果机器已有模型目录，可以使用 `--model-dir 路径`。目录包含 `model.bin`、`config.json`、`tokenizer.json` 和 `vocabulary.txt`。模型权重由上游提供。 [固定版本模型下载页](https://huggingface.co/Systran/faster-whisper-tiny.en/tree/0d3d19a32d3338f10357c0889762bd8d64bbdeba)

## 真实语音与 FLAC 恢复

项目包附有来自 24 位说话人的 48 条 LibriSpeech 录音、原始与复核转写、对照波形和恢复统计。执行 `--check --experiments` 后，可用专用环境中的 Python 重放替换和无损恢复。Windows 将下例中的 `.venv/bin/python` 换成 `.venv\Scripts\python.exe`。

```bash
.venv/bin/python real_speech_demo.py demo 8463-294828-0023 protected.flac --mode flac
.venv/bin/python real_speech_demo.py restore protected.flac restored.wav --mode flac
```

两次命令输入同一口令。独立验收会验证完整录音的恢复，并复算 192 个容量实验条件的统计。图和明细位于 [真实语音对照](evaluation/real_results/paired.png)、[加分实验对照](evaluation/bonus/comparison.png) 和 [容量实验明细](evaluation/bonus/context_plus.csv)。

## 与原论文的对应

这是对 IO-RAE 的课程复现与扩展。实现了关键词提取、候选词生成与筛选、短语定位、可听替换和可逆恢复等环节。原论文的定向 CSA 和基于模型损失的选词仍属于复现缺口。FLAC 恢复是本项目的扩展。 [IO-RAE 原论文](https://arxiv.org/abs/2601.01239)

LibriSpeech 由 Vassil Panayotov、Guoguo Chen、Daniel Povey 和 Sanjeev Khudanpur 等整理，按 CC BY 4.0 提供。项目选取片段、转换为 PCM WAV 并生成替换与恢复版本。各样本的来源和实验划分保存在 `evaluation` 下的清单中。 [LibriSpeech 数据集](https://www.openslr.org/12)

原作者示例的来源、文件哈希及评测数据保存在 [示例清单](evaluation/author_samples/manifest.json)。原作者音频由其项目页提供，本仓库复核其统计，并用随包的 LibriSpeech 录音重新验证可逆恢复。 [作者演示页](https://sites.google.com/view/io-rae/io-rae/)

华为云部署单独在 Ubuntu 24.04 服务器验收。 [云端验收日志](evaluation/huawei-verification.txt) · [现有离线部署流程](DEPLOY_CPU.md)
