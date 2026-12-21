# A023 ORPHEUS：抗源分离的歌声转换主动防御（复现与改进）

> **课程**：北京理工大学《语音识别与合成》大作业  
> **论文**：*ORPHEUS: A Separation-Robust Proactive Defense for Singing Voice Conversion*（USENIX Security 2026，闭源单篇复现）  
> **作者**：刘翰霖（学号 1120240872，人工智能 2401 班，单人组）

本项目从零复现闭源论文 **ORPHEUS** 的全部核心组件（三大损失、可微 Chroma/Bark 心理声学掩蔽、Algorithm 1 优化循环、可微分离代理与黑盒攻击链），并针对黑盒源分离器迁移衰减与真实平台转码失效问题，提出 **Codec-EOT、人声能量抑制、Whisper 内容编码器集成、Open-Unmix 异构双代理交替优化** 四项改进，配套 FastAPI 平台接入服务、Gradio 演示前端及华为云部署包。

---

## 一、核心实验结果速览

| 评测维度 | 核心指标 | 结果 |
|---|---|---|
| **无防御基线（Demucs → Seed-VC）** | 68 片段均值 / 5 片段正式基线 | `0.5487 ± 0.2343` / `0.5785`（与论文 `0.50–0.61` 对齐） |
| **混音基线对比（AntiFake, CCS'23）** | 经 Demucs → Seed-VC 后克隆 SIS | `0.782`（混音分离场景下失效） |
| **中间环节：黑盒 Demucs 穿透** | 分离人声 SIS（越低破坏越深） | **`0.89 → 0.11`**（SNR ≈ 24–25 dB） |
| **主威胁模型（窃取受害歌手音色）** | `r12final` 3 次重复降幅 / 5 片段均值降幅 | **`+0.0996 ± 0.0325` (>3σ)** / **`0.5785 → 0.4536` (−21.6%)**（正常基线 4/4 片段降幅 **25%–30%**） |
| **内容迁移视角（源端保护）** | 5 片段 × 3 次重复歌词 CER 恶化 | **5/5 片段全部恶化（pooled `+0.073`）**，局部旋律偏离 `+338` 音分 |
| **加分项：真实发布信道（AAC 128k）** | 改进前 `r12` vs 编码近似 EOT `r13` | `r12` 克隆相似度反弹至 `0.494`（降幅仅 `0.026`）→ **`r13` 压回 `0.374`（降幅 `0.096`，恢复 3.7 倍）** |
| **延伸：谱域近似净化器抗性** | 净化后克隆 SIS（波形 SNR `23.9→7.3 dB`） | `0.729 → 0.746`（仅微升 `+0.017`） |

详细分析与全套高清可视化图见 [report/刘翰霖0872_A023_ORPHEUS.pdf](report/刘翰霖0872_A023_ORPHEUS.pdf)。

---

## 二、快速开始（已实测可运行）

### 1. 环境安装（Python 3.10+，CUDA 12.4，单卡 2080Ti 显存峰值 <16 GB）

```bash
# 系统需安装 ffmpeg（Ubuntu: sudo apt install -y ffmpeg libsndfile1）
python -m venv venv && source venv/bin/activate
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. 权重与测试数据放置

- **百度网盘权重包**（`orpheus_netdisk_weights.tar.gz`，4.06 GB）：
  - 链接：[https://pan.baidu.com/s/1TnI3XTSUK7tB-Yn_RKjtwg](https://pan.baidu.com/s/1TnI3XTSUK7tB-Yn_RKjtwg)，提取码：`ii8q`
  - 包含：`checkpoints/{bsrnn-vocals, spk_resnetse, seed-vc, rmvpe}/`、`repos/{bsrnn, seed-vc}/` 及 5 片段测试样例。
- **公开来源**（亦可自动拉取，国内建议设置 `export HF_ENDPOINT=https://hf-mirror.com`）：
  - 数据集：MUSDB18（Zenodo `1117372`）
  - 权重：HuggingFace `crlandsc/bsrnn-vocals`、`speechbrain/spkrec-resnet-voxceleb`、`Plachta/Seed-VC`、`openai/whisper-small`、`sigsep/umxl`
- 详细精简打包清单见 [deploy/WEIGHTS_MANIFEST.md](deploy/WEIGHTS_MANIFEST.md)。

### 3. 运行全部单元测试（无需原始大数据集）

```bash
python tests/test_losses.py   # 验证 L_MM / L_CT / L_ID / 可微 Chroma / Bark 掩蔽 / 端到端 protect()
python tests/test_sis.py      # 验证 ResNetSE 说话人验证后端
python tests/test_bsrnn.py    # 验证 BSRNN 可微代理前向形状与梯度回传
```

### 4. 一键端到端保护与攻击链评测

```bash
HF_ENDPOINT=https://hf-mirror.com python scripts/run_protected_eval.py \
  --clip <victim_mix.wav> --ref <other_source_voc.wav> \
  --role target --T 500 --lr 0.03 --lam-SEP 10 --lam-VS 2 --lam-CONT 5 \
  --enc ens3 --id-on-vocals --eot --umx --tag demo_umx
```

---

## 三、前端演示、平台接入与华为云部署

### 1. FastAPI 课程平台接入服务

```bash
HF_ENDPOINT=https://hf-mirror.com uvicorn service.app:app --host 0.0.0.0 --port 8000
# 探活校验
curl http://127.0.0.1:8000/health
# 契约调用示例（支持 preset: fast | standard | umx）
curl -F "audio=@submission/samples/input_mix.wav" \
     -F "method_id=bit_1120240872_orpheus_protection" \
     -F 'parameters={"preset":"fast"}' \
     http://127.0.0.1:8000/process
```

平台接入描述文件见 [submission/method_orpheus.json](submission/method_orpheus.json)（内置示例音频位于 `submission/samples/`）。

### 2. Gradio 可视化交互前端

```bash
# 无 GPU 快速演示模式（加载内置真实样例秒级展示波形、语谱与指标）
python frontend/app.py --demo-mode --port 7860

# GPU 完整实时推理模式
HF_ENDPOINT=https://hf-mirror.com python frontend/app.py --port 7860
```

### 3. 华为云实机部署与公网实测（已完成验证）

- **实例规格**：华为云华北-北京四 `g6.xlarge.4`（4 vCPU / 16 GB RAM / **NVIDIA Tesla T4 16 GB** / 80 GB SSD，Ubuntu 22.04，弹性公网 IP `123.249.123.23`）
- **自启服务**：已配置 `orpheus-api.service`（`:8000`）与 `orpheus-ui.service`（`:7860`）为 `systemd` 开机自启；`src/optimize.py` 采用纯 FP32 时序解耦链式法则梯度累积，10 秒全长无 OOM
- **公网实测结果（2026-12-18）**：
  - `GET http://123.249.123.23:8000/health` → HTTP 200（`cuda: true`，`Access-Control-Allow-Origin: *`）；`GET :7860/` → HTTP 200
  - 10s 音频 `POST /process`：`preset=fast`（T=100）耗时 `337.5s`（`SNR=27.61 dB`，`Linf=0.01324`）；`preset=umx, steps=50` 耗时 `104.4s`（`SNR=30.12 dB`，`Linf=0.01096`），4 项产物全部公网下载验收通过
- 仓库同时内置 [Dockerfile](Dockerfile) 与一键部署脚本 [deploy/huawei_deploy.sh](deploy/huawei_deploy.sh)：

```bash
bash deploy/huawei_deploy.sh 8000 7860
```

---

## 四、项目目录结构

```text
A023_ORPHEUS/
├── src/
│   ├── losses/            # L_SEP (L_MM + L_CT)、L_ID（异构编码器集成）
│   ├── dsp.py             # 可微 12 维 Chroma 与 24 带 Bark 心理声学掩蔽阈值
│   ├── surrogates/        # BSRNN 可微代理 + Open-Unmix (UMX-L) 第二代理
│   ├── encoders/          # HuBERT/WavLM、Whisper 内容编码器、CREPE F0 攻击头
│   ├── metrics/           # ResNetSE 说话人相似度 SIS（Eq.15）
│   ├── optimize.py        # Algorithm 1 主循环 + Codec-EOT + 双代理交替 + NaN 守卫
│   └── visualize.py       # 单实验波形/语谱/指标出图
├── scripts/               # 基线、端到端评测（支持 target/source 双视角）、方差、消融、信道、净化、批量出图
├── tests/                 # 3 套核心单元测试（全部通过）
├── tools/                 # MUSDB18 切片、最远 proxy 歌手选择
├── service/app.py         # FastAPI 课程平台 HTTP 服务（含 /process 与 /health）
├── frontend/app.py        # Gradio 可视化演示前端（支持实时推理与 --demo-mode）
├── submission/            # 平台接入配置 method_orpheus.json 与演示音频样例
├── assets/                # 内置默认远端参考人声 farref_voc.wav（独立运行免数据集）
├── deploy/                # 华为云部署脚本 huawei_deploy.sh 与权重精简清单
├── report/                # 正式报告（MD + PDF）、9 页验收汇报 PPT 及 5 张高清图表
├── Dockerfile
└── requirements.txt
```

## 五、致谢

感谢 ORPHEUS 原论文作者，以及 `seed-vc`、`crlandsc/bsrnn-vocals`、`demucs`、`open-unmix`、`speechbrain`、`AntiFake` 开源社区。
