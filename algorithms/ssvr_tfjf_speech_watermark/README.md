# SSVR + TFJF 语音合法性认证水印系统

> 课程大作业复现项目 · 论文 **A Robust Watermarking Method for Speech Legitimacy
> Authentication Based on SSVR and TFJF**
> F. Xu, J. Li, X. Xu, *Circuits, Systems, and Signal Processing*, **45**: 1374–1401 (2026)
> DOI: [10.1007/s00034-025-03292-6](https://doi.org/10.1007/s00034-025-03292-6)

在语音中嵌入人耳不可感知的鲁棒水印，用于**语音合法性认证**：接收端无需原始音频，
即可判断「这段语音是否由我方授权系统生成、且内容未被篡改」。

| 入口 | 地址 / 文件 |
| --- | --- |
| 线上演示 | `http://1.94.232.200/`（华为云 ECS `ssvr-tfjf-demo`，**当前运行中**） |
| 本地演示 | `python start_demo.py` → `http://127.0.0.1:8000/` |
| 项目报告 | [`docs/项目报告_合并版.docx`](docs/项目报告_合并版.docx)（Word 交付件） |
| 演示与部署手册 | [`docs/线下演示与部署操作手册.md`](docs/线下演示与部署操作手册.md) |
| 提交操作手册（逐步照做） | [`docs/提交操作手册_逐步照做.md`](docs/提交操作手册_逐步照做.md)（填空→重建→改名→推送→网盘→邮件→收尾，含判定标准） |
| 汇报 PPT | `docs/SSVR-TFJF-语音水印复现汇报.pptx` |
| 选题编号 | **N024** —— A Robust Watermarking Method for Speech Legitimacy Authentication Based on SSVR and TFJF |
| 资源下载 | [百度网盘](https://pan.baidu.com/s/1ixZQHA7JBvh6Z7bJuGS1PQ) 提取码 `8888`（源码 zip 含 68 条 THCHS-30 音频 / Word 报告 / 汇报 PPT / 演示录屏） |
| 仓库地址 | https://github.com/lym-lab/algorithm_research_frontend （分支 `feature/group-ssvr-tfjf-speech-watermark`，本组源码在 `algorithms/ssvr_tfjf_speech_watermark/`） |

> **组员与分工**
> 赵佳鑫（学号后 4 位 3493）：早期简化实现与 Web 演示流程、Word 报告与演示手册、部署备选方案、一键演示与环境自检工具
> 李思衡（学号后 4 位 2609）：论文精读与算法复现、THCHS-30 全量实验与消融、可训练判决层、华为云部署、汇报 PPT、平台接入与冷启动验证、课程要求的成果提交与邮件交付

---

## 目录

- [1. 项目简介](#1-项目简介)
- [2. 方法速览](#2-方法速览)
- [3. 快速开始](#3-快速开始)
- [4. 目录结构](#4-目录结构)
- [5. 使用说明](#5-使用说明)
- [6. 实验与结果](#6-实验与结果)
- [7. 两版实现对比](#7-两版实现对比)
- [8. 华为云部署](#8-华为云部署)
- [9. 复现说明与已知偏差](#9-复现说明与已知偏差)
- [10. 交付物与待办](#10-交付物与待办)
- [11. 引用](#11-引用)

---

## 1. 项目简介

| 项目 | 说明 |
| --- | --- |
| 论文方法 | SSVR（分段奇异值比）承载比特 + TFJF（时频联合特征）自适应嵌入深度 |
| 载荷容量 | **50 bps**（500 bit / 10 s @ 16 kHz，每帧 320 点承载 1 bit） |
| 感知指标 | SNR / PESQ / STOI，嵌入深度按帧自适应（0.2 / 0.3 / 0.4） |
| 鲁棒性 | 14 种常用内容保持操作（CPO）+ 10 种去同步攻击（J / TS / PS） |
| 可视化 | 波形对比、频谱对比、TFJF 三分类波形、BER 柱状图、真实场景失效图、两版实现对比图 |
| Web 系统 | 上传 → 嵌入 → 下载 → 检测 → 攻击仿真 → **一键演示**，全流程浏览器可操作 |
| 对比基线 | `src/wm/baseline_dwt.py`：早期简化实现（3 级 DWT + 分段 L2 范数 + 波形缩放）重实现进同一工程，用于消融对比 |
| 云部署 | 华为云 ECS / ModelArts，含一键脚本、备选 compose / nginx / systemd 方案 |
| 演示工具 | `check_env.py` 环境自检、`verify_web.py` 五链路冒烟测试、`start_demo.py` / `.bat` 一键启动 |

---

## 2. 方法速览

```
语音 X ──► 分帧 (lf=320, ln=500) ───────────────────────────────┐
              │                                                   │
              ├─► TFJF:  MFCC(22 mel,11) ─SVD─► S_MFCC            │
              │          加权能量 WHE / WME                       │
              │          ⇒ TFJF-H / TFJF-M                        │
              │          ⇒ 帧分档 WEI1(20%,d=.2) WEI2(40%,d=.3)  │
              │             WEI3(40%,d=.4)                        │
              │                                                   │
              └─► SSVR: 每帧按采样间隔 j 切 x1ᵢ / x₂ᵢ            │
                        各自 3 级 DTCWT → 复近似分量实部           │
                        → SVD → Λ1ᵢ / Λ2ᵢ ⇒ SSVR = Λ1ᵢ/Λ2ᵢ       │
                                    │                             │
                       嵌入：bit=0 ⇒ SSVR' ≤ 1-d                │
                             bit=1 ⇒ SSVR' > 1+d                │
                             Λ'₁,Λ'₂ 按论文式(13)-(18) 更新     │
                             重建 A'' = 2A' − A  (式 19)         │
                                    │                             │
                                    ▼                             ▼
                          含水印语音 X'  ◄── 帧重组 ── 反变换 ◄────┘

提取：X' ─► 分帧 ─► SSVR ─► w'(i) = 1 ⟺ SSVR'(i) > 1
```

**关键实现细节**：双树复小波（DTCWT）的合成取两个支路合成的**半和**，
因此重建信号再做实支路分析时得到 `E = (A″ + A)/2`——嵌入量被衰减为一半。
论文式 (19) 的 `A″ = 2A′ − A` 正是用来抵消这一衰减。
本项目已用数值实验严格验证该关系成立（见 `tests/calibrate_dtcwt.py`）。

---

## 3. 快速开始

### 3.1 环境

```bash
python -V          # 3.9+ （开发环境 3.11 / 3.14 均可）

# 华为云 / Linux / 有 C 编译器
pip install -i https://repo.huaweicloud.com/repository/pypi/simple/ \
    --trusted-host repo.huaweicloud.com -r requirements.txt

# Windows 无 MSVC（pesq 编译失败会中断整条安装）——用最小依赖清单
pip install -i https://repo.huaweicloud.com/repository/pypi/simple/ \
    --trusted-host repo.huaweicloud.com -r requirements-min.txt
pip install pesq        # 可选，失败可忽略：PESQ 显示为空，SNR / BER 不受影响
```

> 推理服务**不依赖 torch**；判决层训练才需要，见 `requirements-train.txt`。

### 3.2 准备数据（论文使用 THCHS-30）

```bash
# 流式下载 THCHS-30 前 60 条（无需下满 6 GB），统一裁成 10 s / 16 kHz / 单声道
python scripts/prepare_data.py --source thchs30 --num-utts 60 --out data/thchs30
# 或使用自己的音频
python scripts/prepare_data.py --source local --wav-dir /path/to/wavs --out data/local
```

> 仓库不含音频（`.gitignore` 已排除 `data/thchs30/wav/`）。缺少数据时「⚡ 一键演示」
> 会自动改用内置合成类语音载波（`src/wm/sample.py`），SNR 与报告数值不同属预期行为。

### 3.3 一条命令自检 + 启动

```bash
python check_env.py      # 环境自检，末行 [READY]
python verify_web.py     # 五链路冒烟测试，末行 [PASSED]
python start_demo.py     # 启动服务并自动打开浏览器（或双击 start_demo.bat）
```

### 3.4 跑核心闭环

```bash
python tests/smoke_test.py             # 自检：DTCWT 重建、嵌入检测闭环、SSVR 统计
python tests/calibrate_dtcwt.py        # 标定：论文式(19) 的 1/2 衰减关系验证
python tests/test_baseline_variants.py # 5 个对比变体在干净载波上零误码往返
```

### 3.5 手动启动 Web 服务

```bash
python -m uvicorn app.server:app --host 0.0.0.0 --port 8000
# 浏览器打开 http://127.0.0.1:8000/
```

---

## 4. 目录结构

```
ssvr_tfjf_watermark/
├── src/wm/                     # 核心算法库
│   ├── dtcwt.py                #   双树复小波（PyWavelets 自建滤波器组 + 完美重建校验）
│   ├── features.py             #   TFJF（MFCC+SVD+加权能量）与 SSVR（分段/DTCWT/SVD）
│   ├── watermark.py            #   嵌入（式 11-19）与提取（式 20）
│   ├── attacks.py              #   14 种 CPO + 10 种去同步攻击
│   ├── metrics.py              #   SNR / 分段 SNR / PESQ / BER / 载荷容量
│   ├── detector.py             #   可训练判决层（我们的改进，GPU 训练）
│   ├── baseline_dwt.py         #   对比基线：简化实现（DWT + L2 范数 + 波形缩放）5 个变体
│   └── sample.py               #   内置演示载波（真实 THCHS-30 优先，缺失时合成）
├── app/
│   ├── server.py               # FastAPI 服务（10 个接口）
│   └── static/index.html       # 前端（零外部依赖，纯原生 JS + Canvas，5 个页签）
├── scripts/
│   ├── prepare_data.py         # THCHS-30 流式下载与预处理
│   ├── run_experiments.py      # 复现论文 Table 1/2/6/7/11 + 出图
│   ├── run_case_study.py       # 真实场景失效案例（加分项）
│   ├── run_baseline_compare.py # 两版实现对比（5 变体 × 14+10 攻击）
│   ├── train_detector.py       # GPU 训练可训练判决层
│   ├── make_report.py          # 生成 docs/复现报告.md（论文逐格对照）
│   ├── make_report_figures.py  # 生成报告配图（论文 vs 本项目）
│   ├── build_docx_report.py    # Markdown → Word（A4/2.5cm/1.5 倍行距/宋体五号/三线表）
│   └── qa_docx_report.py       # Word 结构与语法残留 QA
├── tests/
│   ├── smoke_test.py           # 核心自检
│   ├── calibrate_dtcwt.py      # 式(19) 机理论证
│   ├── ablation_recon.py       # 式(19) 消融
│   ├── diag_mp3_delay.py       # LAME 编码器延迟标定
│   ├── diag_silence.py         # 数字静音帧诊断
│   ├── diag_ssvr.py            # SSVR 自洽性
│   ├── find_filters.py         # 滤波器组构造与完美重建搜索
│   └── test_baseline_variants.py  # 变体往返测试
├── deploy/
│   ├── Dockerfile              # 华为云容器镜像
│   ├── bootstrap.sh            # ECS 一键部署（依赖→服务→nginx→systemd）
│   ├── deploy_to_ecs.py        # 本地打包 + SFTP 上传 + 远程执行 bootstrap.sh
│   ├── cloud_case_study.py     # 云端补跑 PESQ 并回拉合并
│   ├── docker-compose.yml      # 备选：一条命令拉起容器
│   ├── nginx.conf              # 备选：手工 nginx 站点配置
│   ├── wm-watermark.service    # 备选：systemd + venv 单元
│   ├── modelarts/              # ModelArts Notebook 方案
│   └── docs/华为云部署指南.md   # 控制台逐步操作 + 实际部署记录 + 停机/开机流程
├── docs/
│   ├── 项目报告.md / 项目报告_合并版.docx      # 课程报告（Word 交付件）
│   ├── 复现报告.md                            # 论文逐格对照（脚本生成）
│   ├── 线下演示与部署操作手册.md / .docx        # 演示时间轴、开机流程、提交规范
│   └── SSVR-TFJF-语音水印复现汇报.pptx         # 9 分钟汇报
├── results/                    # 实验输出（CSV / JSON / figures/）
├── check_env.py                # 环境自检（5 段式，末行 [READY]）
├── verify_web.py               # Web 五链路冒烟测试（末行 [PASSED]）
├── start_demo.py / .bat        # 一键启动并打开浏览器（端口被占用自动顺延）
├── requirements.txt            # 完整依赖（含 pesq，需 C 编译器）
├── requirements-min.txt        # 最小依赖（不含 pesq，Windows 无 MSVC 用）
└── requirements-train.txt      # 判决层训练依赖（torch）
```

---

## 5. 使用说明

### 5.1 命令行嵌入 / 提取

```python
import sys; sys.path.insert(0, "src")
import numpy as np, soundfile as sf
from wm import WatermarkConfig, embed_watermark, extract_watermark
from wm.metrics import snr_db, pesq, ber

x, fs = sf.read("data/thchs30/wav/A23_150.wav", dtype="float32")
cfg = WatermarkConfig(n_bits=500, frame_len=320, sampling_interval=8)

res = embed_watermark(x, cfg, payload_bits=None)      # 随机比特
det = extract_watermark(res.signal, cfg)

print("SNR", snr_db(x, res.signal), "PESQ", pesq(x, res.signal))
print("BER", ber(res.bits, det["bits"]))                # 无攻击应为 0
```

### 5.2 常用参数

| 参数 | 含义 | 论文取值 | 影响 |
| --- | --- | --- | --- |
| `sampling_interval` (j) | 帧内子段划分间隔 | 1, 2, 4, 8, lf/16, lf/8, lf/4, lf/2 | **j 越大越抗去同步攻击，感知失真越大** |
| `embed_depth` (d) | 嵌入深度 | 0.1 ~ 0.5 | d 越大越鲁棒、SNR 越低 |
| `embed_depth=None` | 启用 TFJF 自适应 | 论文默认 | 按帧能量分 3 档，兼顾感知与鲁棒 |
| `recon_mode` | 重建约定 | `paper` | `paper` = 式(19)；`direct` 用于消融对比与 DWT 基线 |

### 5.3 Web 前端（5 个页签）

| 页签 | 功能 |
| --- | --- |
| ① 水印嵌入 | 上传音频 → 设 j / d / 自适应 → 嵌入 → 查看 SNR / PESQ / BER → 下载 WAV |
| ② 水印检测 | 上传（受攻击的）音频 → 盲检 → 还原载荷文本、SSVR 分布、比特串 |
| ③ 攻击仿真 | 一键跑完 14 + 10 攻击 + 1 真实场景 → BER 柱状图与明细 |
| ④ 方法与参数 | 算法公式、TFJF 分档说明、实现要点 |
| ⚡ 一键演示 | 内置载波 + 默认载荷 `LEGIT-2026`，1 秒内出 6 张指标卡、波形对比、逐攻击柱状图与明细表 |

### 5.4 接口清单（10 个）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 前端单页 |
| GET | `/api/health` | 健康检查（`status` / `fs` / `capacity_bps`） |
| GET | `/api/config` | 默认参数与可选攻击集 |
| GET | `/api/sample.wav` | 下载内置演示载波 |
| GET | `/api/demo` | 一键演示（`full` / `payload` / `j` 可调） |
| POST | `/api/embed` | 上传 → 嵌入 → 指标 + 还原文本 |
| POST | `/api/embed/download` | 同上，直接返回含水印 WAV |
| POST | `/api/detect` | 盲提取（无需原始音频）+ 盲检测判决 |
| POST | `/api/attack` | 单个攻击 + 指标 |
| POST | `/api/simulate` | 14 + 10 攻击 + 1 真实场景批量仿真 |

**盲检测判决判据**：`/api/detect` 除了返回盲提取的比特流与载荷文本，还返回 `detected`
与 `evidence`。判据是**与载荷内容无关的结构性统计量**——嵌入把每一帧的 SSVR 推到 1 的
两侧（bit=0 → SSVR ≤ 1−d，bit=1 → SSVR > 1+d），因此"**SSVR 偏离 1 超过 0.15 的帧占比**"
即可作为"是否存在水印结构"的证据。实测：原始干净语音 **20.4%**，含水印语音 **100.0%**，
受攻击后仍为 **64.2%~100.0%**，阈值取 **50%** 完全可分。

> 早先的实现误用"解出比特流中 1 的占比 > 35%"作判决，会让文本载荷（1 占比低）被误判为
> "未检测到"、让随机载荷被判为"检测到"，判据与语义相反。已修正，详见报告 §5.1。

---

## 6. 实验与结果

```bash
# 复现论文表格（SNR/PESQ 网格、常用攻击 BER、去同步攻击 BER、Ra 特征稳定性）
python scripts/run_experiments.py --manifest data/thchs30/manifest.txt --num-utts 12 --out results

# 真实场景失效案例
python scripts/run_case_study.py --manifest data/thchs30/manifest.txt --num-utts 10 --out results

# 两版实现对比（5 变体）
python scripts/run_baseline_compare.py --manifest data/thchs30/manifest.txt --num-utts 12 --j 8 --out results

# GPU 训练可训练判决层
python scripts/train_detector.py --manifest data/thchs30/manifest.txt --num-utts 40 --out models/detector.pt

# 报告与配图
python scripts/make_report.py --results results --out docs/复现报告.md
python scripts/make_report_figures.py --results results
python scripts/build_docx_report.py --src docs/项目报告.md --out docs/项目报告_合并版.docx
```

产出：

| 文件 | 对应论文 / 用途 |
| --- | --- |
| `results/snr_pesq_grid.csv` | Table 1 / Table 2 |
| `results/ber_common_attacks.csv` | Table 6 / Table 7 |
| `results/ber_desync_attacks.csv` | Table 11 |
| `results/feature_stability.csv` | Table 8 / 9 / 12（Ra） |
| `results/ssvr_stats.csv` | Table 4（SSVR 统计量） |
| `results/case_study.csv` | **我们新增**：12 个真实链路场景 |
| `results/baseline_compare*.csv/json` | **我们新增**：两版实现对比 |
| `results/figures/*.png` | Fig. 4（波形/频谱）、Fig. 5（TFJF 三分类）、BER 图、案例图、对比图 |

**主实验关键数字**（12 条 THCHS-30，j=8，TFJF 自适应）：
无攻击 BER **0.00%**、SNR **20.80 dB**、常见攻击均值 **1.80%**、失同步均值 49.63%。
详见 `docs/复现报告.md`（论文逐格对照）与 `docs/项目报告.md`（分析与局限）。

---

## 7. 两版实现对比

项目组早期有一版简化实现（合成类语音载波、3 级 DWT db4 近似 DTCWT、分段波形 L2 范数代替奇异值、两段波形直接缩放嵌入、奇偶分段 j=1、按能量四分位取深度）。直接引用它的数字并不可比——载波与攻击实现都不同。因此我们把它**重实现进本工程**（`src/wm/baseline_dwt.py`），在**同一批 12 条 THCHS-30 语音、同一 14+10 攻击集、同一指标**下评估，并设计两个中间变体把差异逐项拆开。

| 变体 | 变换域 | SSVR 来源 | 嵌入规则 | 分段 | SNR (dB) | 无攻击 BER | 常见攻击均值 | 失同步均值 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **full（本项目）** | DTCWT | 近似分量 SVD | 式 (13)–(19) | 块交错 j=8 | **20.80** | **0.00%** | **1.80%** | 49.63% |
| dwt_only | DWT db4 | 近似分量 SVD | 直接重建 | 块交错 j=8 | 19.94 | 0.00% | 1.46% | 49.71% |
| scale_only | DTCWT | 近似分量 SVD | 波形缩放 | 块交错 j=8 | 14.91 | 1.51% | 3.24% | 49.94% |
| teammate_j8 | — | 分段 L2 范数 | 波形缩放 | 块交错 j=8 | 12.22 | 0.67% | 2.73% | 49.67% |
| teammate_j1（简化版原样） | — | 分段 L2 范数 | 波形缩放 | 奇偶 j=1 | 12.22 | 0.02% | 14.40% | 50.03% |

1. **变换域不是差距主因**：DTCWT → DWT 只损失 0.86 dB。
2. **嵌入规则影响最大**：换成波形缩放后 SNR 掉 5.89 dB，且无攻击基线 BER 从 0.00% 变成 1.51%（波形缩放不保证跨过判决阈值）。
3. **分段方式决定常见攻击鲁棒性**：j=1 → j=8，常见攻击 BER 从 14.40% 降到 2.73%。
4. **失同步在所有变体上都是 ≈50%**：位同步丢失与实现无关，是方法本身的硬限。

图：`results/figures/baseline_compare.png`；数据：`results/baseline_compare.csv`；单测：`tests/test_baseline_variants.py`。

---

## 8. 华为云部署（已实际上线）

完整逐步操作见 **[deploy/docs/华为云部署指南.md](deploy/docs/华为云部署指南.md)**，
演示当天的开机与自检流程见 **[docs/线下演示与部署操作手册.md](docs/线下演示与部署操作手册.md) §3.2**。

**本项目已部署实例**（2026-12-25 在队友账号上重建）：通用计算增强型 `c7.2xlarge.2`
（8 vCPU / 16 GiB / Intel Ice Lake，**无 GPU**），Ubuntu 22.04.5 LTS，EIP **1.94.232.200**，
按需 **1.7518 元/小时**。**当前状态：运行中**。
**systemd（`wm-watermark`）与 nginx 均已 `enable`，开机约 1 分钟自动恢复服务，无需再上传代码。**

> **历史**：2026-12-14 / 12-21 曾用 GPU 加速型 `pi2.2xlarge.4`（Tesla T4 16 GiB / 8 vCPU / 32 GiB，
> 按需 7.3608 元/小时，实例名 `ecs-6840-a529`）完成首次上线与合并版验收，该实例**已于 2026-12-25 释放**；
> 当时的实测数据与关机前快照保留在 `results/_e2e/cloud_preshutdown.txt`
> （**该快照里的旧 IP 与旧规格属历史记录，不要改动**）。
> 换 CPU 的理由：在线推理不需要 GPU——`bootstrap.sh` 的 `nvidia-smi` 失败会自动跳过、
> torch 默认不装（`INSTALL_TORCH=0`），判决层训练早已在本机 RTX 4060 完成；
> 成本从 7.3608 元/小时降到 1.7518 元/小时。

一键部署（从本机推送到 ECS）：

```bash
python deploy/deploy_to_ecs.py --host 1.94.232.200 --user root --password-file <密码文件>
# 打包 → SFTP → 解包 → bootstrap.sh → systemd uvicorn → nginx 反代 80 → 健康检查
# → http://1.94.232.200/  即可访问前端
# 也可：ECSPW='<root密码>' python deploy/deploy_to_ecs.py --host 1.94.232.200 --user root
# 注：workspace\cloud\ssvr_rsa 是 OpenSSH 格式私钥，paramiko 解析不了，不要用 --key
```

备选部署路径（无需重新走脚本时使用）：

```bash
docker compose -f deploy/docker-compose.yml up -d --build      # 容器
cp deploy/nginx.conf /etc/nginx/sites-available/wm-watermark.conf  # 手工 nginx
cp deploy/wm-watermark.service /etc/systemd/system/            # systemd + venv
```

云端补跑 PESQ（本机无 MSVC 编译不了 `pesq`）：

```bash
python deploy/cloud_case_study.py --host 1.94.232.200 --user root --num-utts 10 \
    --skip-detector --out-suffix _cloud
```

公网验收结果（2026-12-21 合并版实测）：`GET /api/health` → `status ok / fs 16000 / capacity 50 bps`；
`POST /api/embed`（j=8, d=0.3, adaptive）→ HTTP 200、0.53 s、**BER 0.00%**、
SNR 21.3765 dB、**PESQ 2.6421**、载荷编解码完全一致；
`GET /api/demo`（一键演示）→ HTTP 200、1.48 s、SNR 21.2971 dB、PESQ 2.6006、BER 0.00%、422 bits / 422 frames、11 行攻击、载荷 `LEGIT-2026` 完整还原。
嵌入→下载→盲提取闭环已通过：上传含水印 wav 到 `/api/detect` 还原出 `LEGIT-2026`。

要点提醒：

- 代金券**只抵扣 GPU 加速型实例的计算费**，带宽/云硬盘/OBS 单独计费
- **以结算页优惠券下拉框能否选中该券为准**判断适用性
- 推理服务是纯 CPU DSP 计算，**推理用通用型 CPU 实例即可**，GPU 只在训练判决层时用
- **演示/验收结束后请在控制台停机**，按需实例会持续抵扣代金券；开机/关机均需**本人**完成短信验证码（操作保护）

---

## 9. 复现说明与已知偏差

| 项目 | 论文 | 本项目 | 说明 |
| --- | --- | --- | --- |
| DTCWT 实现 | MATLAB DTCWT 工具箱 | PyWavelets 自建双树复小波（PR 误差 1.4e-12） | 论文未给出滤波器族与支路归一化细节，无法逐比特对齐 |
| SSVR 统计量 | Table 4 | **高度吻合**（j=lf/8：1.0277 vs 1.0253；j=lf/2：1.0896 vs 1.1166） | 8 个 j 上均值全部 > 1 且严格单调递增，说明特征构造正确 |
| 式 (19) | `A″ = 2A′ − A` | **已验证严格成立**（`E = (A″+A)/2`） | 消融：跳过该式后无攻击 BER 从 0% 升到 3.66%（`tests/ablation_recon.py`） |
| SNR @ j=8 TFJF | 22.37 dB | **20.80 dB**（低 1.56 dB） | 偏差随 j 收敛，j≥lf/16 时在 ±0.5 dB 内，见下方分析 |
| SNR @ j=1 d=0.3 | 24.26 dB | 21.02 dB（低 3.24 dB） | 同上，小 j 处偏差最大 |
| PESQ @ j=8 TFJF | 3.28 | **2.28**（云端实测，10 条平均） | 与 SNR 偏差同源；本机无 MSVC 时为空 |
| 无攻击 BER | 0 | **0** | ✅ 一致 |
| LF4 低通 / EA 回声消除 | 0% / 0.18% | 8.34% / 4.16% | 论文攻击参数细节不可得，属未消除偏差 |

**SNR 偏差的根因分析**：嵌入引入的失真等于 `|s−1|·(实支路 3 级近似的带内信号)`，
`s−1` 由论文的式 (13)–(18) 决定，与我们的实现完全一致；
差异只可能来自**3 级近似所覆盖频带的信号能量占比**。
我们用双正交滤波器组实测该带约占总能量 85%~90%，
按论文 SNR 反推其占比仅约 16% —— 这正是滤波器族与支路归一化未公开所导致的差异。
`docs/复现报告.md` 给出了**等 SNR 对齐**下的公平鲁棒性对比。

**两个工程伪影源（已在评测前修正，详见 `docs/项目报告.md` §3.4）**：

1. LAME 编码器固定延迟 **1105 采样**（576+529，69.1 ms），不补偿则 MP3 攻击 BER≈50%、SNR 为负；
2. THCHS-30 尾部保存**精确数字零**，零填充到 10 s 会让基线 BER 升到 4.26%，裁剪后归零。

诊断脚本：`tests/diag_mp3_delay.py`、`tests/diag_silence.py`。

**真实场景失效边界（加分项，详见 `docs/项目报告.md` §3.3 / §4.2）**：
常规 IM 转码链路水印存活（MP3 64k×2 → 0.04%），但**带变速的编辑器链路 BER 50.14%**，
即本方法覆盖分发链路、覆盖不了内容再编辑。

---

## 10. 交付物与待办

| 交付物 | 路径 | 状态 |
| --- | --- | --- |
| 源码工程 | `ssvr_tfjf_watermark/`（含 `data/` 与 `results/`） | ✅ |
| 项目报告（Word） | `docs/项目报告_合并版.docx` | ✅ 已按课程命名规范改名为 `赵佳鑫3493_李思衡2609_A Robust Watermarking Method for Speech Legitimacy Authentication Based on SSVR and TFJF.docx` 并随邮件提交 |
| 演示与部署手册 | `docs/线下演示与部署操作手册.md` / `.docx` | ✅ |
| 提交操作手册 | `docs/提交操作手册_逐步照做.md` / `.docx` | ✅ 逐步照做版 |
| 汇报 PPT | `docs/SSVR-TFJF-语音水印复现汇报.pptx` | ✅ |
| 论文逐格对照 | `docs/复现报告.md` | ✅ |
| 华为云部署 | `http://1.94.232.200/` | ✅ 已部署，**当前运行中**（演示/提交前跑 `scripts/check_cloud.py` 自检） |
| GitHub 仓库 | https://github.com/lym-lab/algorithm_research_frontend | ✅ 已 Fork 到 `ye-0602` 并推送接入分支 `feature/group-ssvr-tfjf-speech-watermark`，成果 PR 保持打开供查看与反馈 |
| 组员姓名与学号后 4 位 | 赵佳鑫 3493 / 李思衡 2609 | ✅ 已填入报告封面、手册署名与文件命名 |
| 网盘链接 | [百度网盘](https://pan.baidu.com/s/1ixZQHA7JBvh6Z7bJuGS1PQ) 提取码 `8888` | ✅ 已上传（含 68 条 THCHS-30 音频） |

---

## 11. 引用

```bibtex
@article{xu2026robust,
  title   = {A Robust Watermarking Method for Speech Legitimacy Authentication
             Based on SSVR and TFJF},
  author  = {Xu, Fujiu and Li, Jianqiang and Xu, Xi},
  journal = {Circuits, Systems, and Signal Processing},
  volume  = {45},
  number  = {2},
  pages   = {1374--1401},
  year    = {2026},
  doi     = {10.1007/s00034-025-03292-6}
}
```

数据集：D. Wang, X. Zhang, *THCHS-30: a free Chinese speech corpus*, arXiv:1512.01882.
