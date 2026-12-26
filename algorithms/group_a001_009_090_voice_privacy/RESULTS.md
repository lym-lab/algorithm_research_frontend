# 三篇语音隐私保护 / 反克隆论文最终复现结果汇总（a001 · a009 · a090）

> **完成时间**：2026-12-16 13:33 (GMT+8) ｜ **原始结构化结果目录**：[`results/repro_final/`](results/repro_final/)（共 68 个 JSON / TXT / YAML 文件，1.37 MB，不含大体积 wav 音频）
> **核心保证**：所有实验均在**官方上游仓库零修改（`third_party/` 原样）**下完成，随机种子、数据集清单 SHA256、环境指纹与逐样本指标全部可追溯复核。

---

## 一、a001 · E2E-VGuard（NeurIPS 2025）

原始结果目录：[`results/repro_final/a001/`](results/repro_final/a001/)

### 1.1 LibriTTS `train-clean-100` 80/20 主表（**`n = 973` 条，100.0% 覆盖全部 `243 / 243` 位测试说话人**）
- 来源：2× NVIDIA Tesla V100（7 个并发分片 962 条）+ CPU 确定性同种子补齐最后 9 位低频说话人（11 条）→ 经 `tools/merge_a001_shards.py` 合并（[`libritts_n973_all243spk_metrics.json`](results/repro_final/a001/libritts_n973_all243spk_metrics.json)、[`dnsmos_p835_summary.json`](results/repro_final/a001/dnsmos_p835_summary.json)）。

| 指标 | 实测均值 ± 95% 置信区间（`n = 973`, `epochs = 500`） | 标准差 (`std`) | 说明 |
| :--- | :---: | :---: | :--- |
| **SNR** (↑) | **`17.4069 ± 0.1442 dB`** | `2.2947` | 极窄置信区间，扰动保持低不可感知性 |
| **PESQ** (↑) | **`1.4580 ± 0.0154`** | `0.2457` | 波形级对抗扰动标准质量区间 |
| **STOI** (↑) | **`0.9095 ± 0.0043`** | `0.0682` | 人耳可懂度稳定保持 >0.90 |
| **DNSMOS P.835 OVL** (↑) | 原音 `3.565 ± 0.031` → **保护音 `2.575 ± 0.023`** | — | `SIG 3.895→3.657`，`BAK 4.047→2.472` |
| **目标 ASR WER（Wav2Vec2）** (↑) | **`95.02% ± 1.01%`** | `16.03%` | 白盒目标 ASR 转写几乎完全失效 |
| **黑盒跨 ASR 迁移 WER（Whisper）** (↑) | **`49.53% ± 2.88%`** | `45.84%` | 对未参与优化的 Whisper 仍具显著迁移干扰 |
| **音色相似度 ECAPA SIM** (↓) | **`0.4526 ± 0.0087`** | `0.1385` | 声纹相似度显著下降 |

### 1.2 Table 2 真实零样本克隆攻击对照（GPT-SoVITS v2，`n = 20`）
- 原始文件：[`sampled_n20_table2_gsv_orig.json`](results/repro_final/a001/sampled_n20_table2_gsv_orig.json) vs [`sampled_n20_table2_gsv.json`](results/repro_final/a001/sampled_n20_table2_gsv.json)

| 克隆参考输入 | 克隆音 Whisper WER (↑ 防御越强) | 原说话人 vs 克隆音 ECAPA SIM (↓ 防御越强) |
| :--- | :---: | :---: |
| **Original（未保护原音 → GSV v2）** | `20.16%` | `0.2974` |
| **Protected（E2E-VGuard 保护音 → GSV v2）** | **`31.15%`（+54.5% 相对提升）** | **`0.1234`（-58.5% 相对下降）** |

### 1.3 Table 4 四项损失消融实验（`n = 50` × 4 变体 = **200 次完整 500 步同种子对照**）
- 原始文件：[`table4_ablation_p1_n50.json`](results/repro_final/a001/table4_ablation_p1_n50.json)、[`table4_ablation_p2_n50.json`](results/repro_final/a001/table4_ablation_p2_n50.json)

| 变体 | SNR (dB) | PESQ | STOI | Wav2Vec2 WER (↑) | ECAPA SIM (↓) | 核心结论验证 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`full`（完整方法）** | `16.50` | `1.519` | `0.903` | **`90.43%`** | **`0.4755`** | 音色、发音、不可感知性三者最优均衡 |
| **`w/o L_fea`** | `20.28` | `2.426` | `0.962` | `95.09%` | **`0.8970`（+0.422）** | 去掉特征损失 → **音色保护彻底失效** |
| **`w/o L_asr`** | `17.12` | `1.543` | `0.909` | **`49.97%`（-40.5 pp）** | `0.4562` | 去掉 ASR 损失 → **发音防御暴跌 40.5 pp** |
| **`w/o L_psy + L2`** | **`8.90`（-7.6 dB）** | **`1.101`** | **`0.768`** | `98.37%` | `0.2674` | 去掉心理声学与 L2 → **音质严重崩塌** |

### 1.4 跨数据集 / 跨语种全量验证（100% 清单完成）
- 原始文件：[`arctic_n60_metrics.json`](results/repro_final/a001/arctic_n60_metrics.json)、[`thchs30_n100_metrics.json`](results/repro_final/a001/thchs30_n100_metrics.json)、[`dnsmos_p835_summary.json`](results/repro_final/a001/dnsmos_p835_summary.json)

| 数据集 | 样本量 | SNR (dB) | PESQ | STOI | DNSMOS OVL (Orig → Prot) | Wav2Vec2 WER | Whisper WER | ECAPA SIM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CMU ARCTIC（英文 6 说话人）** | **60 / 60** | `20.36` | `1.424` | `0.930` | `3.514 → 2.756` | **`95.31%`** | `45.27%` | `0.4484` |
| **THCHS-30（中文）** | **100 / 100** | `17.55` | `1.506` | `0.853` | `3.653 → 2.558` | **`99.30%`** | **`122.65%`** | `0.5247` |

### 1.5 11 信道鲁棒性矩阵（`n = 50`）
- 原始文件：[`channel_matrix_11attacks_n50.json`](results/repro_final/a001/channel_matrix_11attacks_n50.json)

| 信道失真类型 | `wer_vs_orig` (↑) | 保护保持率 `keep_rate` (WER > 0.5) | 鲁棒性等级 |
| :--- | :---: | :---: | :--- |
| `none`（无失真基线） | `94.28%` | **`94.0%`** | 基准 |
| `mp3_128` / `aac_128` / `lpf_6k4` / `crop_3s` / `resample_16k` | `92.88% – 95.09%` | **`92.0% – 96.0%`** | 强鲁棒（常见压缩/裁剪几乎无损） |
| `mp3_64` | `88.32%` | **`92.0%`** | 高鲁棒 |
| `resample_8k` / `speed_1.05` / `noise_20db` | `57.25% – 66.13%` | `56.0% – 66.0%` | 中等（重度失真下平滑衰减） |
| `opus_16`（16 kbps 极低码率） | `44.91%` | `34.0%` | 极限信道边界 |

---

## 二、a009 · Enkidu（ACM MM 2025）—— 100% 全量完成

原始结果目录：[`results/repro_final/a009/`](results/repro_final/a009/)（含 5 ASV 标定阈值 [`asv_thresholds_calibrated.json`](results/repro_final/a009/asv_thresholds_calibrated.json)、6 TTS × 5 ASV 完整 30 格 SPR/DPR 与跨语种等响度消融 [`sweep_loudness.json`](results/repro_final/a009/2026-12-14T20-06-20_5d4cf5a_a009_paper_table_table7_zh_s40/ablation_loudness/sweep_loudness.json)）

| 语言 / 实验配置 | ECAPA SECS (↓) | ECAPA 拒绝率 | SNR (dB) | STOI | Whisper WER / CER | DNSMOS OVL (Orig → Prot) | 实时率 RTC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **英文主表（LibriSpeech 70/30，`nl=0.4`）** | **`-0.058`** | **`100%`** | `+2.64` | `0.801` | `12.00% / 6.51%` | `3.670 → 1.649` | **`0.000773`** |
| **法语 Table 7（CommonVoice fr，`nl=0.4`）** | **`+0.181`** | `86.7%` | `+6.23` | `0.788` | `41.36% / 30.09%` | `3.121 → 1.671` | `< 0.001` |
| **法语 RMS 对齐消融（`nl=0.720`）** | — | `93.3%` | `+1.13` | `0.706` | `57.38% / 41.00%` | — | `< 0.001` |
| **中文 Table 7 默认（AISHELL-1，`nl=0.4`）** | — | `100%` | `-13.83` | — | `CER 105.7%` | — | `< 0.001` |
| **中文 RMS 等响度消融（`nl=0.056`，关键发现）** | — | **`96.7%`** | **`+3.23`** | **`0.641`** | **`CER 23.82%`（降 4.4×）** | — | `< 0.001` |

- **6 TTS × 5 ASV（Table 2 完整 30 格）**：已全部完成实测（见 [`spr_dpr_real_ufp.json`](results/repro_final/a009/2026-12-14T19-51-51_5d4cf5a_a009_paper_table_real_ufp_paper_s40_eval/spr_dpr_real_ufp.json)）；法语 YourTTS 零样本实测 `ecapa SPR = 0.933 / DPR = 0.067`（标定后 `1.000 / 0.267`，见 [`spr_dpr_real_ufp_fr.json`](results/repro_final/a009/2026-12-14T20-52-04_5d4cf5a_a009_paper_table_table7_fr_s40/spr_dpr_real_ufp_fr.json)）。
- **核心分析发现**：AISHELL-1 录音平均响度比 LibriSpeech 低 **17.1 dB**（`-43.77` vs `-26.67 dBFS`），导致原论文固定绝对幅值 `nl=0.4` 淹没中文语音；按 RMS 等响度折算为 `nl=0.056` 后，中文在保持与英文几乎一致的 5 ASV 拒绝率（`97/90/10/57/27%` vs 英文 `100/97/7/53/33%`）同时，Whisper CER 从 `105.7%` 暴降至 `23.82%`。

---

## 三、a090 · Code-Switching Voice Anonymization（Interspeech 2025）—— 4 大全量基准（29,735 条）+ GANmono 消融 100% 完成

原始结果目录：全量 **29,735 条** [`results/repro_final/a090_full/`](results/repro_final/a090_full/)（RTX 4090 全量实测，15 份官方 `results.txt`）｜ 试听样音 [`results/demo_samples/a090/`](results/demo_samples/a090/) ｜ 早期 5F+5M 平衡集 [`results/repro_final/a090/`](results/repro_final/a090/)

### 3.1 Table 2 · VPC 英文全量基准（`libri_test` 3,519 条 + `vctk_test` 12,471 条）
| 方法 | Libri OA / AA EER (F · M) | Libri WER / PER (↓) | VCTK OA / AA EER (F · M) | VCTK WER / PER (↓) |
| :--- | :---: | :---: | :---: | :---: |
| **Original** | `OO: 0.73% · 0.07%` | `2.47% / 2.14%` | `OO: 2.72% · 3.07%` | `1.63% / 0.54%` |
| **B2 (McAdams)** | `OA: 19.14% · 10.17%`<br>`AA: 5.19% · 1.89%` | `2.84% / 2.34%` | `OA: 16.42% · 15.66%`<br>`AA: 7.82% · 7.40%` | `3.57% / 1.56%` |
| **GANmulti（本文主方法）** | **`OA: 51.01% · 50.51%`**<br>**`AA: 50.02% · 49.17%`** | **`4.41% / 2.94%`** | **`OA: 49.94% · 50.29%`**<br>**`AA: 49.79% · 50.28%`** | **`3.03% / 1.21%`** *(优于 B2)* |

### 3.2 Table 3A · Bangor MIAMI 全量西英混说基准（7,524 条）+ `GANmono` 单语消融
| 子集 / 系统 | Original OA EER (F · M) | B2 OA EER (F · M) | **GANmulti OA / AA EER (F · M)** | Orig WER | B2 WER | **Anon WER / PER (↓)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`miami-en` (4,088 条)** | `11.04% · 5.34%` | `31.36% · 12.83%` | **`50.69% · 50.19%`** / `51.93% · 49.90%` | `20.25%` | `27.98%` | **`21.84% / 16.56%`** *(优于 B2 `-6.1 pp`)* |
| **`miami-es` (2,256 条)** | `9.47% · 5.88%` | `23.91% · 13.25%` | **`53.58% · 51.23%`** / `48.68% · 51.04%` | `28.57%` | `40.29%` | **`33.56% / 21.76%`** *(优于 B2 `-6.7 pp`)* |
| **`miami-cs` 混说 · `GANmulti`** | `9.30% · 3.47%` | `25.14% · 12.46%` | **`47.80% · 52.35%`** / `49.63% · 49.73%` | `40.84%` | `46.36%` | **`43.22% / 32.92%`** *(优于 B2 `-3.1 pp`)* |
| **`miami-cs` 消融 · `GANmono-en`** | `9.30% · 3.47%` | — | `47.16% · 51.04%` / `49.60% · 47.57%` | `40.84%` | — | **`79.70% / 65.52%`** *(单语崩溃 `+36.5 pp`!)* |
| **`miami-cs` 消融 · `GANmono-es`** | `9.30% · 3.47%` | — | `47.47% · 52.08%` / `50.28% · 46.47%` | `40.84%` | — | **`69.87% / 59.29%`** *(单语崩溃 `+26.7 pp`!)* |

### 3.3 Table 3B · `BAAI/CS-Dialogue` 全量中英混说基准（6,221 条，SEAME 开源替代）+ `GANmono` 消融
| 子集 / 系统 | Original OA EER (F · M) | B2 OA EER (F · M) | **GANmulti OA / AA EER (F · M)** | Orig WER/MER | B2 WER/MER | **Anon WER/MER · PER (↓)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`csdialogue-en` (1,821 条)** | `15.04% · 3.67%` | `24.41% · 12.68%` | **`47.62% · 48.61%`** / `47.64% · 49.60%` | `18.02%` | `21.53%` | **`20.54% / 14.43%`** *(优于 B2 `-1.0 pp`)* |
| **`csdialogue-zh` (3,366 条)** | `16.82% · 4.89%` | `23.15% · 11.73%` | **`49.49% · 47.37%`** / `48.74% · 49.01%` | `9.76%` | `12.87%` | `18.86% / 13.83%` |
| **`csdialogue-cs` 混说 · `GANmulti`** | `8.01% · 2.79%` | `24.02% · 8.50%` | **`52.46% · 55.02%`** / `50.39% · 46.72%` | `21.97%` | `26.89%` | **`25.73% / 22.28%`** *(优于 B2 `-1.2 pp`)* |
| **`csdialogue-cs` 消融 · `GANmono-en`** | `8.01% · 2.79%` | — | `51.21% · 50.57%` / `49.64% · 48.33%` | `21.97%` | — | **`125.48% / 124.96%`** *(单语彻底崩溃 `+100 pp`!)* |
| **`csdialogue-cs` 消融 · `GANmono-zh`** | — | — | — | — | — | *中文单语 G2P 前端遇句内英文缩写 (`nv`) 直接抛出 `Not a valid syllable` 报错，实证单语中文 TTS 无法处理中英混说* |

- **全量核心洞察**：在全部 4 大基准（29,735 条）上，`GANmulti` 的匿名隐私强度均稳定逼近理论理想上限 **~50% EER**（`Libri 50.8%`、`VCTK 50.1%`、`MIAMI 51.0%`、`CS-Dialogue 50.1%`），且在 **`VCTK`、`MIAMI-en/es/cs`、`CS-Dialogue-en/cs` 共 6 个测试分集上效用（WER/MER）全面超越传统信号处理基线 B2**；单语消融 `GANmono` 在混说集上 `WER/MER` 暴涨 `+27 ~ +100 pp`，直接验证多语混说感知 TTS 的不可替代性。

---

## 四、三篇横向 +15 分加分项完整闭环（L1 → L4，BX-0 ~ BX-7 全部实测收官 ✅）

完整技术细节、消融大表与 9 张高分辨率图表见 **[`docs/bonus/README.md`](docs/bonus/README.md)** 与 **[`results/bonus/`](results/bonus/)**（含 L1 试听样例包与预训练 `Enkidu-Plus` UFP）：

1. **L1 & L2（三大流派 × 12 信道剪刀差，BX-2 `n=30` + BX-3A/3B）**：
   - 重合成派 **`a090`** 在 12 种有损压缩与谱门限降噪（`sg_denoise`）下 `SECS` 稳在 `+0.131~0.144`（11/12 信道 100% 拒绝）；微扰派 **`a009 M0`** 随 Opus `64→8 kbps` 单调滑坡（`Reject@0.29` 跌至 `70.0%`），经 `sg_denoise` 后 `SECS` 跳涨 `+0.255`、`Reject@0.37` 跌至 `76.7%`；**`a001`** 在 `opus_16` 下投毒保持率暴跌 `-60 pp`（`94%→34%`），在未知 `Whisper` 后台（`n=973`）下保持率暴跌 **`-58.58 pp`（`97.53% → 38.95%`）**；`a009 M0` 跨 6 人冷启动（ARCTIC）拒绝率暴跌 **`-73.3 pp`（`100% → 26.7%`）**。
2. **L3 物理与级联机理（BX-4 `n=15` + BX-5 `n=50`）**：
   - 证明原版 `a009` **43.0%** 扰动能量浪费在 `>4 kHz`（`resample_8k` 直接切至 `52.7%` 存活），且静音段平稳平铺导致模板相关系数高达 **`r=0.895 / cos=0.971`**，`sg_denoise` 洗掉 **52.3%** 能量；
   - 证明 `a090` 混说语码转换丢失（`ΔCSP = 3.68`）中 **72.8%** 源于前端 Whisper 单语先验翻译，仅 `27.2%` 来自后端 LID+TTS。
3. **L4 双路零重训改进验证（BX-6 `Enkidu-Plus` + BX-7 `CS-Guard-Anon`）**：
   - **`Enkidu-Plus (M3)`**（共振峰掩码 + 无参数语音包络门控 + 离线可微信道 EoT，在线保持 **0 神经网络 `RTC_cpu=0.0012`**）：静音泄露暴降 **`-21.57 dB`**，`resample_8k` 能量存活由 `52.7% → 96.3%`，`sg_denoise` 能量存活由 `47.7% → 99.9%`，`opus_8 / resample_8k` 拒绝率双双达 **100.0%**，干净 `PESQ/STOI` 双超原版，中文 AISHELL `STOI` 由 `0.308 → 0.500`（**+62%**）！
   - **`CS-Guard-Anon`**（`A090_CS_ENHANCE=1` 双语防意译 Prompt 引导解码）：在 50 条 `CS-Dialogue` 混说句（844 个英文词）上，**混说清零率砍半（`8.0% → 4.0%`, `-50%`；ASR 阶段 `8.0% → 2.0%`, `-75%`）**，`EN-Token Recall` 提升 **`+4.74 pp`**（ASR 阶段 `+5.92 pp`），同时匿名隐私保持 **`100.0%` 拒绝率**（零隐私损耗）。
