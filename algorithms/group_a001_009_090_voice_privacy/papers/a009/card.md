# 论文卡：a009（Enkidu）

> 依据：`docs/paper_a009_raw.txt`（ACM MM 2025 全文，14 页）+ 官方仓库 `third_party/Enkidu`（`main`）。
> 规则同 a001：无依据写 `TODO(未核实)`，数字必须来自 `results/runs/`。

## 1. 基本信息

| 项 | 值 |
| --- | --- |
| 题目 | Enkidu: Universal Frequential Perturbation for Real-Time Audio Privacy Protection against Voice Deepfakes |
| 会议 / 年份 | ACM MM 2025（第 33 届，Dublin），DOI `10.1145/3746027.3755629` |
| 作者 | Zhou Feng, Jiahao Chen, Chunyi Zhou, Yuwen Pu, Qingming Li, Tianyu Du, Shouling Ji |
| 论文文件 | `docs/paper_a009_raw.txt`（用户提供 PDF：`2507.12932v2.pdf`） |
| 开源仓库 / commit | https://github.com/NoobCodeNameless/Enkidu（`main`，2026-12-10 clone） |
| license | **无 LICENSE 文件**（仅在 `.gitignore`/README 无授权条款）→ 公开 demo 前需问作者 `TODO(未核实)` |
| 权重 | **不提供扰动权重**：UFP 由用户自己的音频现场优化（这正是它的卖点）；依赖 `speechbrain/spkrec-ecapa-voxceleb`（HF 公开） |
| 复现负责人 | LLX |
| slug | `a009` |

## 2. 一句话任务与威胁模型

**任务**：为某个用户优化一个**可复用的频域扰动 δ**（UFP, Universal Frequential Perturbation），
之后对该用户的**任意长度**音频只需 STFT → 把 δ 平铺/裁剪到帧上 → iSTFT，就能得到受保护音频 x̃，
使攻击者用 x̃ 训练/克隆出的语音在 ASV 上**不被判为本人**，同时可懂度与自然度基本不变。

**与 a001 的根本区别**（这决定了指标口径）：

| | a001 E2E-VGuard | a009 Enkidu |
| --- | --- | --- |
| 扰动 | 逐条优化 500 步 | **一次性**优化，之后复用 |
| 时效 | RTF≈79（不可能实时） | **RTC≈1e-3（可实时）** |
| 域 | 波形域 ℓ∞ 球（ε=8/255） | **STFT 复数域**（实部/虚部分别扰动） |
| 目标 | ASR 转写 + 6 编码器 | ECAPA 声纹嵌入 + 感知损失 |
| 攻击面 | 微调/零样本 TTS + ASR | 零样本 TTS 克隆 + ASV 验证 |

**威胁模型（§3）**：攻击者只能拿到公开发布的音频，做 TTS 克隆（黑盒，可能先重采样/归一化/去噪）；
防御者控制发布前的音频，必须**在边缘设备上实时**完成保护。保护分两层：
Shallow（克隆音与"受保护音"不像）/ Deep（克隆音与"原始本人"也不像）。

## 3. 能力集与输入输出契约

| 项 | 值 | 依据 |
| --- | --- | --- |
| 能力集 | `{protect}`（无检测、无载荷） | 方法即"生成受保护音频" |
| 输入 | 任意长度单声道 wav；内部统一 **16 kHz** | `enkidu_cli.py:38-44` |
| 输出 | 同长度 16 kHz wav，幅值 clamp 到 [−1,1] | `core/enkidu.py:206` |
| 训练数据 | 用户自己的 N 条干净语音（论文 100 条取 70% 训练） | 论文 §5.1 |
| 随机性 | `torch.randn` 初始化 UFP、`torch.rand` 帧掩码、`random.randint` 偏移，**全无种子** | `core/enkidu.py:280-281,177-181` |
| 最短音频 | STFT 帧数 < `frame_length`(120) 时退化为"只扰动前 size2 帧" | `core/enkidu.py:169-171` |

## 4. 方法四段拆解

| 段 | 变换域 | 嵌入/处理 | 关键超参 | 复现风险 |
| --- | --- | --- | --- | --- |
| ① 变换 | STFT（n_fft=1024, hop=512, win=1024, hann） | 得到复数谱 S∈C^{1×513×T} | 三参数代码写死 | 窗/帧参数写死，改动即不可比 |
| ② 扰动 | **复数谱实数/虚部分别加** | δ_r, δ_i 形状 [1,513,L_u]，沿时间平铺；训练时随机时间偏移 + 以 1−r 概率保留帧 | L_u=120 帧、mask_ratio r=0.3、noise_level η=0.4 | 论文 §5.1 与 README 默认值不一致（README 30 帧、CLI 默认 0.1） |
| ③ 平滑 | 频域 | Wiener 滤波（用前 10 帧估噪）抑制突变 | `noise_smooth=True` | 会改变可懂度与保护强度，论文未给开关的影响 |
| ④ 优化 | 声纹嵌入 | `L = (1 − MSE(E(x),E(x̃))) + 0.1·L_per`，Adam(lr=0.1, wd=0.2)，K 步 | K=40（README 默认）、α=0.1 | 损失是"1−MSE"，量纲很大（实测 loss≈−230），学习率不调会发散/饱和 |

## 5. 论文报告的指标与测试条件

| 表/图 | 条件 | 数值 | 能否复现 |
| --- | --- | --- | --- |
| Table 2 | 6 个 TTS × 5 个 ASV，**需要先克隆再验证** | SPR 平均 87.59%、DPR 75.86%；MOS 3.01、STOI 0.71、CER/WER 0.00% | SPR/DPR **不能**（要跑 6 个 TTS + 5 个 ASV）；**STOI/WER 能** |
| Table 3 | 5 个 ASV 的 EER 阈值 | ECAPA 0.2922 / X-Vector 0.9379 / ResNet 0.3136 / Cam++ 0.3770 / ERes2Net 0.3950 | 阈值可直接用；EER 本身需按 VPC 协议重训 ASV → 不能 |
| Table 4 | noise_level 0.1→1.0 | SPR/DPR/STOI/CER/WER 全表 | **ASV 侧代理能**（SECS + 阈值拒绝率）、STOI 能、WER 能 |
| Figure 3a | RTC vs 音频长度（1–100 s） | GPU < 0.0006、CPU < 0.001 | **完全能**（本机 CPU/GPU 各测一遍） |
| Figure 3b | 显存 | 60 s 音频 < 70 MB | 能近似测（`torch.cuda.max_memory_allocated`） |

## 6. 复现风险

- **R1 无种子**：UFP 初始化与帧掩码都裸随机 → 同数据两次训练结果不同（本仓库补 `stable_seed`，D3）。
- **R2 超参不一致**：论文 120 帧 / README 30 帧；论文噪声 0.4 / CLI 默认 0.1。**以论文为准**。
- **R3 训练集语义**：论文用"**单个说话人**的 100 条"，我们只有 24 条不同说话人的 LibriSpeech 片段。
  UFP 是"用户特定"的，跨说话人训练会稀释效果 → 我们的数与论文不可直接比（D4）。
- **R4 SPR/DPR 依赖 TTS**：没有 TTS 就没有论文口径的 SPR/DPR，只能用 **SECS + EER 阈值**做代理（D5）。
- **R5 无权重**：UFP 每次都要现场训练（20 条 × 40 步 ≈ 8 min），部署时要么预训练要么缓存。
- **R6 无 LICENSE**。
