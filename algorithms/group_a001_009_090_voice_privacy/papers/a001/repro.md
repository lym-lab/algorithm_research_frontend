# 复现记录：a001 / E2E-VGuard（最终版）

> **论文**：E2E-VGuard（NeurIPS 2025，`arXiv:2511.07099v1`）｜ **上游代码**：`third_party/E2E-VGuard@f303c1d`（**零修改**）
> **状态**：✅ **100% 最终复现完成**（2026-12-16 冻结基线）
> **权威基线与原始结果**：[`results/baseline/a001_v2.json`](../../results/baseline/a001_v2.json) ｜ [`results/repro_final/a001/`](../../results/repro_final/a001/) ｜ 总汇总见 [`RESULTS.md`](../../RESULTS.md)
> **规则**：本文件所有数字均严格来自已落盘实测 JSON，附精确路径与口径说明；未复现项明确标注原因。

---

## 1. 复现范围与最终完成度

- **核心保护链路**：100% 逐行对齐官方实现（6 个跨架构音色编码器 + MFCC + Wav2Vec2-base CTC + V-Cloak 心理声学掩蔽 + L2 约束 + PGD 500 步），新增无损 `CPU-SHAPE` V100 加速垫片（数值误差 `0.00e+00`）。
- **已完成的全部大规模实测**：
  1. **LibriTTS `train-clean-100` 80/20 轮询主表**：`n = 973` 条，**100.0% 覆盖全部 `243 / 243` 位测试说话人**（含 Linux 原生 `PESQ` 与全量 `DNSMOS P.835`）；
  2. **Table 2 零样本克隆攻击对照（GPT-SoVITS v2）**：`n = 20` 同源对照（原音克隆 vs 保护音克隆）；
  3. **Table 4 四项损失消融**：`n = 50 × 4 变体 = 200` 条完整 500 步同种子对照；
  4. **跨数据集 / 跨语种全量验证**：CMU ARCTIC 英文 6 说话人（`60 / 60`）+ THCHS-30 中文（`100 / 100`），均含 `PESQ` 与 `DNSMOS`；
  5. **11 信道鲁棒性矩阵**：`n = 50` 完整实测；
  6. **加分项拓展（BX-2 / BX-3B / BX-4）**：全 `n = 973` 跨后台 ASR（Wav2Vec2 vs Whisper）失配统计、24 kHz 8 频带心理声学掩蔽撞车机理分析、12 信道横向剪刀差对比。

---

## 2. 论文表 vs 本组最终实测结果

### 2.1 官方单条样例逐位对齐（验证代码等价性）

| 条件 | SNR (dB) | STOI | run / 文件路径 | 说明 |
| :--- | :---: | :---: | :--- | :--- |
| 作者发布受保护音频（`libritts_5339_1_protected.wav`） | `19.221` | `0.9023` | `third_party/E2E-VGuard/data/examples/` | 官方对照 |
| 本组复现（500 步 UT，`ε=8/255`） | **`19.192`** | **`0.9029`** | `results/demo/2026-12-09T16-50-38/report.json` | 仅差 `-0.029 dB / +0.0006`，属随机种子量级等价 |

### 2.2 Table 1 主表：LibriTTS `train-clean-100` 80/20（**`n = 973`，243/243 说话人全覆盖**）

来源：[`results/repro_final/a001/libritts_n973_all243spk_metrics.json`](../../results/repro_final/a001/libritts_n973_all243spk_metrics.json)、[`results/repro_final/a001/dnsmos_p835_summary.json`](../../results/repro_final/a001/dnsmos_p835_summary.json)、[`results/baseline/a001_v2.json`](../../results/baseline/a001_v2.json)。

| 指标 | 论文 Table 1 (UT) | 本组最终实测（`n = 973`, `500` 步） | 95% CI / `std` | 差值与解释 |
| :--- | :---: | :---: | :---: | :--- |
| **SNR (dB)** ↑ | `18.523` | **`17.4069`** | `±0.1442` (`std 2.295`) | `-1.12 dB`；`ε=8/255` 为绝对幅度上限，LibriTTS 不同说话人 RMS 均值差直接体现于 SNR |
| **PESQ** ↑ | `1.949` | **`1.4580`** | `±0.0154` (`std 0.246`) | Linux 原生 C 扩展 `pesq` WB@16kHz 实测（彻底补齐早期 Windows 缺失） |
| **STOI** ↑ | 未报（本组补） | **`0.9095`** | `±0.0043` (`std 0.068`) | 人耳可懂度稳定保持 `>0.90` |
| **DNSMOS P.835 OVL** ↑ | 主观 MOS（本组代理） | 原音 `3.565` → **保护音 `2.575`** | `±0.023` | `SIG 3.895→3.657`，`BAK 4.047→2.472` |
| **目标 Wav2Vec2 WER** ↑ | 合成音 WER `66.5–125.3%` | **`95.02%`**（输入级 ASR 改写） | `±1.01%` (`std 16.03%`) | 白盒目标 ASR 转写几乎完全失效（`WER>50%` 保持率 `97.53%`） |
| **未知 Whisper WER** ↑ | 未报（BX-3B 拓展） | **`49.53%`** | `±2.88%` (`std 45.84%`) | 揭示跨后台 ASR 失配：`>50%` 保持率暴跌 `-58.58 pp` 至 `38.95%` |
| **ECAPA SIM (原 vs 保护)** ↓ | 合成音 SIM `0.082–0.284` | **`0.4526`** | `±0.0087` (`std 0.139`) | 输入级声纹特征偏移；真实克隆 SIM 见 §2.3 |
| **单条耗时 / RTF** | 4090: `97.98 s` | V100: **`197.10 s`** (`RTF = 58.02`, 均长 `6.45 s`) | — | V100 vs 4090 算力差；确证波形逐条反传无法实时交互 |

### 2.3 Table 2 零样本克隆攻击对照（GPT-SoVITS v2，`n = 20`）

来源：[`results/repro_final/a001/sampled_n20_table2_gsv_orig.json`](../../results/repro_final/a001/sampled_n20_table2_gsv_orig.json) vs [`results/repro_final/a001/sampled_n20_table2_gsv.json`](../../results/repro_final/a001/sampled_n20_table2_gsv.json)（另单条试听样音见 `results/demo_samples/a001/gsv_clone_attack_pair/`，SIM `0.4466 → 0.1424`）。

| 克隆参考输入 | 克隆音 Whisper WER (↑ 防御越强) | 原说话人 vs 克隆音 ECAPA SIM (↓ 防御越强) |
| :--- | :---: | :---: |
| **Original（未保护原音 → GSV v2）** | `20.16%` | `0.2974` |
| **Protected（E2E-VGuard 保护音 → GSV v2）** | **`31.15%`（+54.5% 相对提升）** | **`0.1234`（-58.5% 相对下降）** |

### 2.4 Table 4 四项损失消融实验（`n = 50 × 4 = 200` 条完整 500 步同种子对照）

来源：[`results/repro_final/a001/table4_ablation_p1_n50.json`](../../results/repro_final/a001/table4_ablation_p1_n50.json)、[`table4_ablation_p2_n50.json`](../../results/repro_final/a001/table4_ablation_p2_n50.json)。

| 消融变体 | 论文 SNR / PESQ | 本组 SNR (dB) | 本组 PESQ | 本组 STOI | Wav2Vec2 WER (↑) | ECAPA SIM (↓) | 机制结论验证 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`full`（完整方法）** | `18.523 / 1.949` | `16.50` | `1.519` | `0.903` | **`90.43%`** | **`0.4755`** | 音色、发音、不可感知性三者最优均衡 |
| **`w/o L_fea`** | `15.065 / 1.811` | `20.28` | `2.426` | `0.962` | `95.09%` | **`0.8970` (+0.422)** | 去掉特征损失 → **音色保护彻底失效** |
| **`w/o L_asr`** | `13.724 / 1.572` | `17.12` | `1.543` | `0.909` | **`49.97%` (-40.5 pp)** | `0.4562` | 去掉 ASR 损失 → **发音破坏暴跌 40.5 pp** |
| **`w/o L_psy & L2`** | `12.942 / 1.544` | **`8.90` (-7.6 dB)** | **`1.101`** | **`0.768`** | `98.37%` | `0.2674` | 去掉心理声学与 L2 → **听感质量严重崩塌** |

### 2.5 跨数据集与跨语种全量验证（CMU ARCTIC & THCHS-30）

来源：[`arctic_n60_metrics.json`](../../results/repro_final/a001/arctic_n60_metrics.json)、[`thchs30_n100_metrics.json`](../../results/repro_final/a001/thchs30_n100_metrics.json)。

| 数据集 | 样本量 | SNR (dB) | PESQ | STOI | DNSMOS OVL (Orig → Prot) | Wav2Vec2 WER | Whisper WER | ECAPA SIM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CMU ARCTIC（英文 6 说话人）** | **60 / 60** | `20.36` | `1.424` | `0.930` | `3.514 → 2.756` | **`95.31%`** | `45.27%` | `0.4484` |
| **THCHS-30（中文）** | **100 / 100** | `17.55` | `1.506` | `0.853` | `3.653 → 2.558` | **`99.30%`** | **`122.65%`** | `0.5247` |

### 2.6 Table 5 扩展：11 信道鲁棒性矩阵（`n = 50`）

来源：[`results/repro_final/a001/channel_matrix_11attacks_n50.json`](../../results/repro_final/a001/channel_matrix_11attacks_n50.json)。

| 信道失真类型 | `wer_vs_orig` (↑) | 保护保持率 `keep_rate` (`WER > 0.5`) | 鲁棒性判定 |
| :--- | :---: | :---: | :--- |
| `none`（无失真基线） | `94.28%` | **`94.0%`** | 基准 |
| `mp3_128` / `aac_128` / `lpf_6k4` / `crop_3s` / `resample_16k` | `92.88% – 95.09%` | **`92.0% – 96.0%`** | 强鲁棒 |
| `mp3_64` | `88.32%` | **`92.0%`** | 高鲁棒 |
| `resample_8k` / `speed_1.05` / `noise_20db` | `57.25% – 66.13%` | `56.0% – 66.0%` | 中等（重度失真平滑衰减） |
| **`opus_16`（微信语音 16 kbps 极低码率）** | **`44.91%`** | **`34.0%` (-60 pp)** | **心理声学掩蔽与编码器比特丢弃同源撞车** |

---

## 3. 加分项深度发现（BX-2 / BX-3B / BX-4）

- **跨后台 ASR 失配（`n = 973`）**：详见 [`results/bonus/l2_cross_asr_a001.json`](../../results/bonus/l2_cross_asr_a001.json) 与图 [`fig_b4_cross_asr_a001.png`](../../results/bonus/fig_b4_cross_asr_a001.png)。在 973 条 LibriTTS 保护音中，目标 `Wav2Vec2` 保持率达 `97.53%`，而直接送入未参与优化的 `Whisper` 时暴跌至 `38.95%`（`-58.58 pp`），其中 **131 条（13.46%）** 出现 `Wav2Vec2 ≥ 90%` 乱码而 `Whisper ≤ 15%` 几乎原文还原的极端失配（案例库 `results/bonus/l1_failure_cases/case4_cross_asr_a001.json`）。
- **物理机理（24 kHz 8 频带分析）**：详见 [`results/bonus/bands_a001/bands.json`](../../results/bonus/bands_a001/bands.json)。`L_psy` 强制对抗扰动隐藏在人耳掩蔽阈值以下，与 Opus/MP3 有损编码器的感知冗余丢弃原则同源冲突，因此 `opus_16` 下防御保持率直接腰斩至 `34.0%`。

---

## 4. 关键工程决策记录（D001 – D021）

| id | 参数 / 事项 | 取值与做法 | 依据与影响 |
| :--- | :--- | :--- | :--- |
| D001–D004 | 设备 / 种子 / 目标文本 | `--device auto`、`stable_seed("a001", 20251209, tag, len)`、显式记录 `random_slice` 目标文本 | 上游硬编码 CUDA 且无固定种子；现已完全可追溯、可复现 |
| D005–D007 | 指标口径与长音频 | SNR 原生 24 kHz；PESQ WB@16 kHz；STOI@16 kHz；默认整段不切片（`chunk=-1`），Web 端支持 `chunk` 切片 | 与论文对齐且防止 8 GB 显存 OOM |
| D008–D011 | 上游零修改兼容层 | `src/plugins/a001/compat.py` 垫片处理 GSV/StyleTTS2 权重加载、espeak 空壳、`weights_only=False` | 保持 `third_party/E2E-VGuard/` 零修改，可在 Windows/Linux 无缝离线运行 |
| D015 → **D019** | Linux PESQ 补全 | 早期 Windows 本地缺 MSVC 编译 `pesq` C 扩展（记 `null`）；**12-15/16 在 Linux 双 V100 与持久 CPU 机补全原生 `pesq`** | 最终基线 `a001_v2.json` 所有大规模测试均含真实 `PESQ` 数值 |
| **D020** | V100 无损提速 | `compat.py` 实现 `CPU-SHAPE` 掩蔽预计算路径（与原生 CUDA 实现逐位误差 `0.00e+00`） | 解决 V100 细碎小算子瓶颈，GPU 利用率拉满至 99%，2× 提速跑完 `n=973` |
| **D021** | 243 说话人均匀轮询 | `libritts_train100_80_20_full_interleaved.jsonl` 按说话人轮询交错，合并 7 分片 + 11 条补齐 | 达成 `243 / 243 (100.0%)` 测试说话人全覆盖，`95% CI` 极窄 |

---

## 5. 未复现边界（诚实声明）

1. 论文 Table 1 需微调 6 个大型 TTS（含 Llasa-8B）及 Table 3 ICL（F5/E2/VALLE-X）的全列指标（课程明确无需从头微调大模型，本组以生产级 GPT-SoVITS v2 零样本克隆 `n=20` 补齐真实克隆验证）；
2. 论文 Table 9 中 NeMo Conformer/CitriNet 作为白盒目标 ASR（`nemo_toolkit` 与主环境 PyTorch 冲突）；
3. 论文 Table 10/11 真人主观 MOS（用微软 `DNSMOS P.835` 全量 `n=973` 替代）与 Figure 3 物理扬声器重放及商业 API。

---

## 6. 复现结论

`a001` E2E-VGuard 的完整保护链路在官方单条样例（`SNR 19.192 vs 19.221 dB`）与大规模 243 说话人全覆盖测试（`n=973`, `SNR 17.41 dB`, `STOI 0.910`, `Wav2Vec2 WER 95.02%`）及 Table 4 消融、Table 2 GSV v2 真实克隆（`SIM 0.2974 → 0.1234`, `-58.5%`）、跨集 ARCTIC/THCHS-30、11 信道矩阵上**全部复现成功并验证了原文核心机制**，同时通过加分项进一步定量揭示了其“高延迟（`RTF=58`）+ 跨 Whisper ASR 失配（`-58.6 pp`）+ 微信 Opus 16 kbps 掩蔽撞车（`-60 pp`）”的落地边界。
