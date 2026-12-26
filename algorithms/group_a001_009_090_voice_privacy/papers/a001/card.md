# 论文卡：a001（E2E-VGuard）

> 依据：`docs/paper_raw.txt`（arXiv:2511.07099v1 全文，21 页）+ 官方仓库 `third_party/E2E-VGuard`（commit `f303c1d`）。
> 规则：无依据处必须写 `TODO(未核实)`，不得用推测填充。

## 1. 基本信息

| 项 | 值 |
| --- | --- |
| 题目 | E2E-VGuard: Adversarial Prevention for Production LLM-based End-to-End Speech Synthesis |
| 会议 / 年份 | NeurIPS 2025（第 39 届） |
| 作者 | Zhisheng Zhang, Derui Wang, Yifan Mi, Zhiyong Wu, Jie Gao, Yuxin Cao, Kai Ye, Minhui Xue, Jie Hao |
| 论文链接 | https://arxiv.org/abs/2511.07099 ｜ 项目页 https://wxzyd123.github.io/e2e-vguard/ |
| 开源仓库 / commit | https://github.com/wxzyd123/E2E-VGuard ｜ `f303c1d74d0a0309e397b720baf3b22458d97268`（main，2026-12-09 clone） |
| license | 仓库**无 LICENSE 文件**，仅 README 末尾有 disclaimer；公开发布/演示前需问作者（§10 待确认项） |
| 权重地址 | 见 §4；VITS `pretrained_ljs.pth` 仅 Google Drive 手动下载，其余走 HF |
| 复现负责人 | （本仓库单人复现，见 README） |
| slug | `a001` |

## 2. 一句话任务与威胁模型

**任务**：给定原始语音波形 x（24 kHz），在**只改音频、不改任何下游模型**的前提下，优化一段人耳不易察觉的对抗扰动 δ，得到受保护语音 x′ = Clamp(x + δ, −1, 1)，使"攻击者拿 x′ 去做 ASR 转写 + TTS 克隆"时：

1. **音色被破坏**：克隆出的语音与原说话人声纹相似度 SIM 显著下降；
2. **发音被破坏**：ASR 把 x′ 转写成另一段（语义通顺的）目标文本 y_t，文本-音频对错位，微调/零样本合成出来的语音听不清。

**威胁模型（论文 §3.1）**：

- 攻击者能拿到公开发布的音频，**看不到**任何文本标注；文本由其后台 ASR 自动产生（例：字节火山引擎声音复刻 API、GPT-SoVITS WebUI 的 Whisper 一键标注）。
- 攻击者可以做：ASR 转写、零样本克隆、少样本/全参微调、商业 API，以及（§4.6）去噪、重采样、Mel 重建、MP3、滤波、重放录音。
- 攻击者**不能**做：访问防御者本地模型/扰动、修改已发布音频的对抗优化过程。
- 防御目标：**保护说话人身份与发音内容**（不是检测水印、不是溯源、不是提取载荷）。因此本方法 `supports = {protect}`，没有 detect/localize/extract 语义。

## 3. 能力集与输入输出契约

| 项 | 值 | 依据 |
| --- | --- | --- |
| 能力集 | `{protect}`（保护/嵌入扰动）。无检测、无载荷、无时间轴 | 方法本身即"生成受保护音频" |
| 输入 | 任意单声道 wav（仓库 `protect.py` 用 `librosa.load(sr=24000)` 取采样率、`torchaudio.load` 取波形；**多声道未处理**） | `protect.py:49-51`, `E2E_VGuard.py:415` |
| 输出 | 与输入等长的 24 kHz 单声道 wav（`_protected.wav`），幅值 ∈ [−1, 1] | `protect.py:41-52` |
| 最短时长 | 代码对 <1 s 的音频右补零到 1 s，输出再裁回原长 | `E2E_VGuard.py:417-418, 558` |
| 采样率 | 输出 24 kHz；内部 ASR/编码器统一 16 kHz；GSV 分支 32 kHz、StyleTTS2 分支 24 kHz | `protect.py:26`, `E2E_VGuard.py:51,212,258` |
| 分帧参数 | VITS `spectrogram_torch` 用配置 `tts_models/configs/LibriTTS_VITS.json`（filter 2048 / hop 512 / win 2048 @24k）；GSV 用 n_fft 2048 / hop 640 / win 2048 @32k；Style 用 n_fft 2048 / win 1200 / hop 300 @24k | 代码逐行 |
| 随机性 | 初始噪声 `torch.randn` **无种子**；目标文本起点 `random.randint` **无种子** | `E2E_VGuard.py:421, 442`（→ 本仓库补种子，见 §13-D003） |

## 4. 权重清单（复现必需，缺一不可）

| 组件 | 文件 | 来源 | 大小 |
| --- | --- | --- | --- |
| VITS 后验编码器 | `checkpoints/VITS/pretrained_ljs.pth` | Google Drive `1q86w74Ygw2hNzYP9cWkeClGT5X25PvBT`（论文 README 指定） | 138.9 MB |
| GPT-SoVITS 后验编码器 | `.../gsv-v2final-pretrained/s2G2333k.pth` + `s1bert25hz-5kh-...ckpt` | HF `lj1995/GPT-SoVITS` | 106 MB + 155 MB |
| StyleTTS2 风格编码器 | `checkpoints/StyleTTS2/base_models/epochs_2nd_00020.pth` + `config.yml` | HF `yl4579/StyleTTS2-LibriTTS` | 771 MB |
| CosyVoice CAM++ | `checkpoints/CosyVoice/base_models/CosyVoice-300M/campplus.onnx` | HF `FunAudioLLM/CosyVoice-300M` | 28 MB |
| WavLM 声纹 | `checkpoints/wavlm/*` | HF `microsoft/wavlm-base-plus` | 378 MB |
| 目标 ASR | `checkpoints/wav2vec2-base-960h/*` | HF `facebook/wav2vec2-base-960h` | 361 MB |
| StyleTTS2 辅助（仓库自带） | `tts_models/styletts2/Utils/{ASR/epoch_00080.pth, JDC/bst.t7, PLBERT/step_1000000.t7}` | 随仓库分发，已在 git 内 | 94.6 + 21.0 + 25.2 MB |

**缺失情况**：`pretrained_ljs.pth` 不在 HF/GitHub，只在 Google Drive（国内需代理），是本项目唯一的"非自动下载"权重；其余均可用 `make pull-weights` 自动拉取。论文**未发布数据处理脚本与训练配置**（LibriTTS 微调脚本、CMU ARCTIC/THCHS30 实验配置、商业 API 脚本均未开源）。

## 5. 方法四段拆解（变换域 → 嵌入 → 检测 → 判决）

本方法没有"检测-判决"环节，对应位置是**保护效果评测**，故按论文 §3.3–3.5 拆成四段：

| 段 | 变换域 / 位置 | 嵌入或检测 | 关键超参 | 复现风险 |
| --- | --- | --- | --- | --- |
| ① 音色扰动（timbre） | 6 个编码器的**隐空间特征**：VITS `enc_q`+`flow`、GSV `enc_q`+`flow`（32k）、MFCC(40)、WavLM-base-plus hidden、CosyVoice CAM++（192 维）、StyleTTS2 style encoder（128 维） | 最小化 `L_fea = Σ_i CS(E_i(x), E_i(x′)) + CS(M(x), M(x′))`（UT，余弦相似度越小越好）；T 模式则对目标说话人取负号 | 编码器权重：CosyVoice 项 ×0.5；总权重 α=500 | 6 个编码器的**权重版本**与论文一致（同一份 HF checkpoint），但 `torch.load` 对新版 torch 的 `weights_only` 默认值敏感 |
| ② 发音扰动（pronunciation） | 目标 ASR 的 **CTC 后验**（wav2vec2-base-960h） | 最小化 `L_asr = CTC(ASR(x′), y_t)`，把 x′ 强行推向目标文本 y_t | y_t 从论文给定 461 词长文本 `long_script` 中随机截取 | 目标文本是**随机截取**的，论文无种子；长度对齐规则 `len(y_t)=len(y_orig)` 由代码实现 |
| ③ 心理声学掩蔽（imperceptibility） | **STFT 幅度谱**（`masker.py` 的频域掩蔽阈值 θ_x） | 惩罚 `max(0, p_{x′−x}(f) − θ_x(f))` 的均值，即扰动功率谱不得高于原音频掩蔽阈值 | β=5e-3；外加 ℓ2 项权重 0.1 | 掩蔽模型是 V-Cloak 的 MATLAB→Python 移植，帧长/窗型/听觉模型参数均按代码 |
| ④ 优化与投影（PGD） | 波形域 ℓ∞ 球 | `δ ← Clamp(−sign(∇_x C), −ε, ε)`，`x′ ← Clamp(x+δ, −1, 1)`；SGD(lr=1e-3, wd=0.95)，连续 5 步 loss 上升则 lr 减半（下限 1e-6） | ε=8/255≈0.0314；500 迭代 | **代码与论文 Algorithm 1 不一致**：代码用 `δ = lr·(−sign(grad))`（步长 = lr），论文写 `−sign(∇)`（步长 = 1）。见 §7 风险 R2 |

目标函数（论文 Eq.1，代码 `E2E_VGuard.py:521`）：

```
L = L_asr·1 + L_fea·500 + L_psy·5e-3 + L_2·0.1
```

## 6. 论文报告的指标与测试条件

| 表 | 条件 | 关键数值 | 我们能否复现 |
| --- | --- | --- | --- |
| Table 1 UT | LibriTTS 保护后**微调** 6 个 TTS，再合成、ASR(WER)/ECAPA(SIM) | WER 66.471(GSV)…95.740(VITS)；SIM 0.123…0.106；**SNR 18.523 / PESQ 1.949** | WER/SIM **不能**（需微调 6 个模型，课程明确"无需训练"且 8 GB 显存不够）；**SNR/PESQ 能** |
| Table 1 T | 同上，targeted | WER 94.812…125.299；SIM 0.284…0.245；**SNR 20.470 / PESQ 2.324** | 同上：SNR/PESQ 能 |
| Table 2 | 7 个零样本 TTS（Index/FireRed/Step-Audio/Spark/XTTS/FishSpeech/Dia） | UT 平均 WER 21.603 / T 23.604；SIM 0.008–0.208 | **单列部分可复现**：XTTS-v2 可本地跑，见 §8 |
| Table 3 | ICL 类 TTS（F5/E2/VALLE-X） | UT WER 10.776(F5)/SIM 0.053 | 可选（F5-TTS 需另装） |
| Table 4 | 消融（去掉 L_psy&L2 / L_fea / L_asr） | 无 L_psy&L2：SNR 12.942、PESQ 1.544；完整：18.523 / 1.949 | **能**（只跑保护 + SNR/PESQ，不需要 TTS） |
| Table 5 | 数据增广鲁棒性（13 种） | VITS/GSV 的 WER/SIM | 保护侧能跑，WER/SIM 侧不能（需微调） |
| Table 9 | 换 7 种目标 ASR | SNR 12.8–19.4 / PESQ 1.63–2.09 | 部分（wav2vec2 之外的 NeMo 模型要另装） |
| §A 时间开销 | 4090，LibriTTS 平均 | UT 97.982 s / T 111.495 s（约 6 s 音频） | **能对比**（本机 4070 8 GB，预期更慢） |
| Table 10/11 | 主观 MOS | UT 保护音 3.522±0.218 | **不能**（无被试） |

## 7. 复现风险（写报告"局限"直接用）

- **R1 权重可得性**：`pretrained_ljs.pth` 仅 Google Drive；国内/华为云需代理。缺失则 VITS 编码器无法加载，`L_fea` 少一项，与论文不可比。
- **R2 代码 ≠ 论文 Algorithm 1**：论文写 `δ = Clamp(−sign(∇L), −ε, ε)`，代码写 `delta = self.lr * sign(grad) * -1` 且 `lr` 会随 plateau 衰减。**以代码为准**（官方实现是唯一可执行事实），并在报告中说明。
- **R3 随机性未固定**：初始噪声、目标文本起点、Speaker 选择均无种子 → 同一条音频两次跑出的受保护音频不同，SNR/WER 有抖动。本仓库补 `stable_seed`（§13-D003），属**偏离**，需在报告中声明。
- **R4 硬编码 CUDA**：`protect.py:36`、`toolbox.py:64` 直接 `torch.device("cuda")`，无 CPU 降级；`toolbox.py` 还要求 `espeak` 后端（Windows 无 espeak-ng 时 StyleTTS2 构建失败）。
- **R5 依赖陈旧**：`requirements.txt` 写 `torch==2.3.0`、`numpy==1.23.4`、`numba==0.56.4`（仅 py≤3.10）、`onnxruntime-gpu`；且 `E2E_VGuard.py` 顶部 `import whisper` / `nemo` 但 requirements 未列。
- **R6 显存**：论文 4090 24 GB，单条 98 s；本机 4070 8 GB，长音频需切片（切片会破坏全局掩蔽阈值与 ASR 上下文，属**实现偏离**）。
- **R7 评测口径**：论文的 WER 是"**合成语音**经 Whisper-medium 转写"的 WER，不是"受保护音频本身"的 WER。只测后者会严重低估/高估保护效果，报告中必须写清口径。

## 8. 本组复现边界（写什么 / 不写什么 / 为什么）

**做**（推理 + 评测，不训练）：

1. 完整复现保护流程（6 编码器 + MFCC + wav2vec2 CTC + 心理声学掩蔽 + PGD 500 步）；
2. 论文 Table 1/4 的**不可感知性列**（SNR、PESQ、另加 STOI）；
3. 论文 §4.5 消融的三个"去项"版本（只跑保护侧 + SNR/PESQ）；
4. **发音侧直接证据**：受保护音频经目标 ASR 与 Whisper 转写的前后文本与 WER（口径 = ASR(x′) vs ASR(x)，论文机制的直接体现，但不是 Table 1 的合成语音 WER）；
5. **单模型零样本下游验证**：用本地可跑的零样本 TTS（首选 XTTS-v2）对 x / x′ 做克隆合成，再用 Whisper + ECAPA 算 WER/SIM，给出"论文 Table 2 中 XTTS 一列的对照值"；
6. 微信/短视频链路模拟（MP3/AAC/16k/8k 重采样/加噪/裁剪）下的保护存活率（加分项 L1/L2 素材）；
7. FastAPI + 单页前端（上传 → 保护 → 试听 → 增广攻击 → 复评 → 下载）。

**不做**：

- 6 个 TTS 的微调（Table 1 的 WER/SIM 列）——课程明确"无需训练"，且 8 GB 显存不可行；
- 16 个 TTS / 3 个商业 API 的全覆盖——权重与账号均不可得；
- 主观 MOS（Table 10/11）——无被试；
- 真实重放实验（Figure 3）——无设备条件。

**为什么这样切**：论文的"保护方法"是纯推理优化，"效果验证"却依赖 16 个下游合成器。课程 25 分看方法正确性、10 分看数字对齐——因此把 25 分做实（逐行对齐官方实现），把 10 分落在**唯一不依赖微调就能对齐的列**（SNR/PESQ/时延）加一列可本地复现的零样本模型（XTTS），其余诚实标注无法复现及原因。

## 9. 论文未覆盖的条件（→ 加分项素材）

1. **社交平台二次压缩**：论文只测 MP3/滤波/重采样单点，未测"微信 8k Opus / 抖音 AAC 128k + 响度归一 + 1.05× 变速"的组合链路；
2. **剪辑**：只发前 3 s 时，目标文本长度与音频长度失配（论文 §3.4 提到"长音频配短文本"但未实验）；
3. **重放 + 二次压缩叠加**（Figure 3 只测重放）；
4. **保护耗时 vs 音频长度**的标度关系（论文只给平均值 97.982 s）；
5. **目标文本选择策略**的影响（随机截取 vs 语义相关），论文只做了定性讨论。
