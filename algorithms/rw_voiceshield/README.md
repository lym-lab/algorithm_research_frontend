# RW-VoiceShield 复现与改进项目

本项目复现 Interspeech 2024 论文 *RW-VoiceShield: Raw Waveform-based Adversarial Attack on One-shot Voice Conversion*（原文音频任务，不含 TFG 部分），在此基础上补做了真实传输信道下的退化测试和基于可微信道模拟的 EoT 对抗微调改进，并封装了 Web 演示界面与华为云部署脚本。

小组成员：郝领强、高若涵

## 1. 环境安装

支持 Python 3.10 / 3.11（Windows 与 Linux 均可，代码自动检测 CUDA，无显卡时自动使用 CPU）：

```bash
git clone https://github.com/GFDDFDGHJ/RW-VoiceShield-Course.git
cd RW-VoiceShield-Course
pip install -r requirements.txt
```

Ubuntu / Debian 环境建议提前安装音频和字体基础包：

```bash
sudo apt-get update && sudo apt-get install -y libsndfile1 ffmpeg fonts-wqy-zenhei
```

## 2. 下载模型权重

训练和推理所需的 9 项权重合计约 2.04 GB，未直接提交到仓库，请通过百度网盘下载 `RW-VoiceShield_weights.zip` 并在项目根目录解压（解压后自动生成 `weights/` 目录）：

- 百度网盘链接：https://pan.baidu.com/s/1Un8GcALI25l_y9SH0ZqwYQ?pwd=hjxw
- 提取码：`hjxw`

解压后运行校验脚本确认文件完整：

```bash
python verify_weights.py
```

目录结构见 [weights/README.md](weights/README.md)。

## 3. 运行方式

### 启动 Web 前端

```bash
python app.py --host 0.0.0.0 --port 7860
```

浏览器打开 `http://127.0.0.1:7860/`，可直接选用内置的 5 组 VCTK 样例（含 10 秒长音频）或上传本地音频，支持切换白盒 CS、白盒 MSE、黑盒 CS 与改进版 EoT 模型，以及无损、MP3、OGG/Opus、8 kHz 重采样、3.4 kHz 低通、20 dB 白噪、谱门控降噪等信道，点击运行后输出 4 段 WAV 音频试听/下载、声纹相似度、音质指标及波形/功率谱图。

### 命令行运行

```bash
python protect_cli.py \
  --protected samples/preset_5_long10s/protected.wav \
  --content samples/preset_5_long10s/content.wav \
  --alternate samples/preset_5_long10s/alternate.wav \
  --model eot_pcs_w --snr-db 20 --channel opus \
  --output-dir outputs/cli_demo
```

结果输出到 `outputs/cli_demo/`，包含 4 段 16 kHz WAV 音频、诊断图 `diagnostic.png` 和指标文件 `metrics.json`。

## 4. 华为云部署

详细步骤见 [HUAWEICLOUD_DEPLOY.md](HUAWEICLOUD_DEPLOY.md)。在华为云 ECS（Ubuntu 22.04）放行安全组 TCP `7860` 端口后，直接运行：

```bash
chmod +x deploy_huaweicloud.sh
./deploy_huaweicloud.sh
```

本组已在华为云华北-北京四区（`x1.4u.8g`，4 vCPU / 8 GiB，Ubuntu 22.04）完成实测部署，公网访问地址 `http://123.249.30.91:7860/`，纯 CPU 环境下热启动单次推理耗时约 3–16 秒（随音频长度变化）。

## 5. 主要实验结果

### VCTK 0.92 全量 1,050 组测试（ECAPA-TDNN 阈值 0.328）

| 方法 | 设置 | 条件 ASR (95% CI) | 原文 ASR | 全量 PSR (95% CI) | 原文 PSR | SNR (dB) | PESQ-WB | eSTOI |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B-w | FreeVC + Griffin-Lim | 33.3% (27.5%–39.4%) | 53% | 99.8% (99.4%–100.0%) | 99% | 3.97 | 1.635 | 0.771 |
| P-CS-w | FreeVC 白盒 (100k 步) | 49.3% (41.0%–58.4%) | 94% | 99.6% (99.1%–100.0%) | 82% | 19.96 | 2.090 | 0.839 |
| P-MSE-w | FreeVC 白盒 (100k 步) | 93.3% (87.3%–97.5%) | 70% | 43.1% (32.5%–55.4%) | 99% | 20.04 | 1.719 | 0.775 |
| P-CS-b | VCTK 对数 Mel 代理 (30k 步) | 35.6% (27.5%–43.9%) | 85% | 100.0% (100.0%–100.0%) | 95% | 20.11 | 2.061 | 0.897 |
| P-MSE-b | VCTK 对数 Mel 代理 (30k 步) | 35.2% (26.6%–44.5%) | 74% | 100.0% (100.0%–100.0%) | 97% | 19.93 | 2.381 | 0.922 |

### 真实信道退化与 EoT 改进对比（210 组均衡测试集）

| 信道条件 | 原 P-CS-w ASR | EoT-P-CS-w ASR | 提升 | EoT-P-CS-w PSR | 原 P-MSE-w ASR / PSR |
|---|---:|---:|---:|---:|---:|
| 无损 PCM16 | 51.69% | 62.78% | +11.1 pp | 99.05% | 92.86% / 42.38% |
| MP3 有损压缩 | 52.25% | 60.56% | +8.3 pp | 99.52% | 92.26% / 44.76% |
| OGG/Opus | 51.12% | 60.00% | +8.9 pp | 99.05% | 91.07% / 39.52% |
| 8 kHz 重采样 | 69.10% | 73.89% | +4.8 pp | 95.71% | 86.90% / 34.29% |
| 3.4 kHz 低通 | 61.80% | 68.33% | +6.5 pp | 96.19% | 87.50% / 34.76% |
| 20 dB 白噪声 | 54.49% | 61.11% | +6.6 pp | 98.57% | 77.38% / 79.05% |

相关实验代码见 `experiments/eval_channels.py` 和 `experiments/train_eot.py`。

## 6. 目录结构

```text
├── app.py                   # FastAPI 后端入口
├── engine.py                # 推理、信道模拟、FreeVC 克隆、ECAPA 验证与绘图
├── protect_cli.py           # 命令行推理脚本
├── verify_weights.py        # 权重校验脚本
├── static/index.html        # Web 前端页面
├── samples/                 # 5 组 VCTK 测试样例与 presets.json
├── vendor/                  # Wave-U-Net 与 FreeVC / WavLM 推理代码
├── experiments/             # 真实信道评测与 EoT 微调脚本
├── weights/                 # 模型权重目录（从百度网盘下载后解压到此）
├── Dockerfile               # Docker 镜像配置
├── deploy_huaweicloud.sh    # 华为云部署启动脚本
└── HUAWEICLOUD_DEPLOY.md    # 华为云部署说明
```
