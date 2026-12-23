# A045 正式 30 条基础实验报告（formal30）

生成时间：2026-11-21  
范围：10 位独立测试说话人 × 3 条 = 30 条 LibriSpeech dev-clean 语音 × 8 个变体 × 6 个条件 = 1,440 条记录  
状态：**已完成，30/30 样本、0 失败；未应用任何检测阈值，不包含 TPR/FPR 或论文数值复现结论。**

关联文档：

- [方法身份核验](METHOD_IDENTITY.md)
- [A_T payload 诊断](AT_PAYLOAD_DIAGNOSIS.md)
- [PA-TFM 诊断](PATFM_DIAGNOSIS.md)
- [独立校准与系统级 Any-survival 设计](CALIBRATION_DESIGN.md)
- [阈值迁移创新实验设计](THRESHOLD_TRANSFER_DESIGN.md)
- [Smoke Test 报告](SMOKE_REPORT.md)

---

## 1. 结论摘要

1. **A（官方 AudioSeal）**：clean 原始 presence 均值 1.000；MP3、OPUS、RS8、LP3400 下均值均 ≥0.999；GN20 下降至 **0.499 ± 0.136**，30 条中 14 条 mean presence ≥0.5。payload 位窗全对 170/180（GN20 为 20/30）。
2. **P（PerTh decoder confidence，非独立检测器）**：clean 0.999；GN20 降至 **0.644 ± 0.238**（23/30 ≥0.5）；其余条件下均值 ≥0.996。
3. **Parallel_A_P（A+P 直接相加）**：clean 1.000；GN20 降至 **0.663 ± 0.192**（23/30 ≥0.5）；其余条件下均值 ≥0.999。GN20 下相对 P 的增益有限，说明两通道在噪声下退化相关，OR 不能简单相加。
4. **A_T（历史 step-600 适配权重）**：presence 稳定在 0.943–0.954，但 16 bit payload **位窗全对 0/180**，平均位准确率 0.508–0.552，处于随机水平；只能作为 **presence-only 诊断分支**，不能称完整水印复现。
5. **PA-TFM（本项目独立 Eq.4 实现，自选常数）**：SNR 34.72 dB、PESQ 4.642，但原始检测分数仅 0.016–0.044，30 条在全部条件下均无 presence ≥0.5。**高 SNR + 低检测**来自默认掩码过度衰减，不是论文结果。
6. **MaskNet_AT_P（历史路由权重）**：掩码均值 A=0.998、P=1.000，路由输出相对 Parallel_AT_P 的残差功率在 NA 为 **-68.5 dB**、OPUS 为 **-7.4 dB**；实际接近恒等映射，**不是论文 MaskNet**。
7. **质量权衡**：A 的 SNR 27.00 dB / PESQ 4.458，P 为 15.64 dB / 4.395，Parallel 为 15.28 dB / 4.312。A 的不可听性明显优于 P；Parallel 的额外质量代价主要来自 P 通道（相对 A：ΔSNR -11.72 dB，ΔPESQ -0.145）。
8. **鲁棒性主结论**：在本实验的有损编码、重采样和低通条件下，A/P/Parallel 的原始检测分数基本不掉；**GN20 是唯一造成大幅退化的条件**。LP3400 使 A 的端到端 SNR 相对 NA 下降 17.23 dB（水印高频被滤除），但检测分数几乎不变（Δprimary ≈ -0.001）。
9. **本报告不提供阈值化 TPR/FPR**：表中 “mean presence ≥0.5 的条数” 只是原始分数的描述性计数，阈值 0.5 未经本数据校准；30 条正例也不足以支撑 TPR@1%FPR。

---

## 2. 数据与协议

### 2.1 样本

| 字段 | 值 |
|---|---|
| 数据源 | LibriSpeech dev-clean（OpenSLR SLR12，CC BY 4.0；清单 `data/bench/manifest.json`） |
| 测试集 | 10 位独立测试说话人 × 3 条 = 30 条 |
| 时长 | 6.02–11.93 s，均值 8.42 s，总计 252.66 s |
| 采样率 / 声道 | 16 kHz / 单声道 |
| 消息 | `1010000001000101`（16 bit；论文未固定消息） |
| 校准集 | 30 位不同说话人、300 条负样本，**未用于本实验**；留给阈值迁移 pilot/正式校准 |

> 这 10 位说话人是 A095 的随机目标池，不是 A095 的评测说话人；30 位校准说话人来自 A095 评测集，但其 A095 具体评测语句已排除。数据只读引用，不修改 A095 项目。

### 2.2 变体（8）

| 变体 | 身份 | 本报告定位 |
|---|---|---|
| `clean` | 不加水印 | attacked-clean 对照 |
| `A` | 官方 AudioSeal 生成器 + 官方检测器 | 主方法 |
| `A_T` | 历史 `v0.2.0-latent600` step-600 适配权重 | **presence-only 诊断** |
| `P` | PerTh 生成器 + decoder confidence | 主方法（proxy，非独立检测器） |
| `Parallel_A_P` | `x + δ_A + δ_P` | 主方法（系统级 OR） |
| `Parallel_AT_P` | `x + δ_A_T + δ_P` | 诊断 |
| `PA_TFM` | 本项目 Eq.4 独立实现，默认自选常数 | 诊断（检测失败） |
| `MaskNet_AT_P` | 历史路由权重 | 诊断（接近恒等） |

### 2.3 条件（6）与实际攻击参数

| 条件 | 实现 | 实际参数（30 条统计） |
|---|---|---|
| `NA` | 无处理 | 恒等 |
| `MP3` | libsndfile / libmp3lame 默认 VBR | 平均 45.59 kbps（41.49–52.05），平均 48,135.6 bytes |
| `OPUS` | OGG/OPUS 默认 | 平均 28.37 kbps（26.51–29.24），平均 29,879.7 bytes |
| `GN20` | 高斯白噪声，20 dB SNR | 每条片段使用 `20261121 + clip_index` 作为种子；同一片段的所有变体共享同一噪声张量 |
| `RS8` | 16k → 8k → 16k 重采样往返 | 中间采样率 8,000 Hz |
| `LP3400` | 3.4 kHz 低通（`lowpass_biquad`） | cutoff 3,400 Hz |

> MP3/Opus 使用库默认参数，不是论文未公开的攻击配置；GN20 为逐片段确定性种子，不是全局单一噪声张量。

### 2.4 打分定义（全部为原始分数）

- **A / A_T presence**：AudioSeal 检测器 presence 输出在时间窗上的均值；
- **A / A_T bit accuracy**：检测器逐窗 16 bit 判决与目标消息的平均一致率；本报告中的 “位窗全对” 要求所有窗口、所有 bit 均正确（比逐帧聚合后再判决更严格）；
- **P**：PerTh decoder confidence 的原始均值（非取整）；
- **主分数（primary）**：方法所用通道分数的最大值（A→A；A_T→A_T；P→P；Parallel→max(A,P)；以此类推）；
- **质量**：端到端 vs 原始 clean 的 SNR/PESQ-WB/STOI，以及 vs attacked clean 的同一组指标；PESQ 为 WB 模式。

---

## 3. 运行与可追溯产物

| 项 | 值 |
|---|---|
| 开始/结束（UTC） | 2026-11-21T15:16:17 / 15:37:26 |
| 总耗时 | 1,269.09 s（21.15 min）；单样本均值 42.18 s |
| 主机 / 并发 | ecs-743c，8 vCPU，无 GPU；4 threads |
| 记录 | 30 条 `record.json`、30 条逐样本 `metrics.csv`、1 条汇总 `metrics.csv` |
| 音频 | 1,440 个 WAV（30 样本 × 8 变体 × 6 条件），证据目录 749 MB |
| 配置签名 | `6bf2381ac5cfc388946a71d3ead6401fcfa8c1919c4938d1a29dd6d9e023b7d5` |
| 状态 | `samples_ok=30`、`rows=1440`、`failures=[]`、`final_success=true` |
| 校验 | `evidence/bench/formal30/checksums.sha256` 1,504 项全部通过 |
| 分析产物 | `evidence/bench/formal30_analysis/`（`summary.json`、7 张 CSV、10 张图） |
| 分析校验 | `evidence/bench/formal30_analysis/checksums.sha256` 全部通过 |

逐样本目录结构：

```text
evidence/bench/formal30/samples/test_<utterance>/
  record.json          # 样本元数据、原始分数、质量、攻击元数据、音频路径
  metrics.csv          # 逐变体 × 条件的平铺指标
  audio/<variant>/<condition>.wav
```

分析器会把 `formal30` 与 `formal30_analysis` 分开保存，避免分析产物污染原始 run 的校验和。runner 支持断点续跑：同一 `--out` 重跑会跳过已完成的 `record.json`，配置签名不一致时拒绝混写。

---

## 4. 质量结果（clean 与攻击）

### 4.1 Clean（NA）质量

| 方法 | SNR dB（mean ± SD） | PESQ-WB | STOI |
|---|---:|---:|---:|
| clean | n/a（无残差） | 4.644 ± 0.000 | 1.0000 ± 0.0000 |
| A | 27.00 ± 3.30 | 4.458 ± 0.050 | 0.9986 ± 0.0008 |
| A_T | 29.12 ± 1.77 | 4.012 ± 0.271 | 0.9962 ± 0.0024 |
| P | 15.64 ± 0.81 | 4.395 ± 0.078 | 0.9933 ± 0.0015 |
| Parallel_A_P | 15.28 ± 0.72 | 4.312 ± 0.092 | 0.9920 ± 0.0017 |
| Parallel_AT_P | 15.43 ± 0.81 | 3.939 ± 0.270 | 0.9897 ± 0.0026 |
| PA_TFM | 34.72 ± 0.79 | 4.642 ± 0.002 | 0.9999 ± 0.0000 |
| MaskNet_AT_P | 15.43 ± 0.81 | 3.941 ± 0.269 | 0.9897 ± 0.0026 |

A 的 SNR 说话人聚类 95% CI 为 [25.37, 28.58] dB，PESQ 为 [4.434, 4.481]，STOI 为 [0.9983, 0.9989]；P 的 SNR CI 为 [15.19, 16.13] dB。完整区间见 `summary.json` 的 `cluster_clean`。

**配对差（同一片段，NA；10 位说话人聚类 bootstrap 95% CI）**：

| 对比 | ΔSNR dB | ΔPESQ | ΔSTOI |
|---|---:|---:|---:|
| A − P | +11.360 [+9.609, +12.937] | +0.063 [+0.035, +0.090] | +0.005 [+0.005, +0.006] |
| Parallel − A | -11.720 [-13.181, -10.130] | -0.145 [-0.173, -0.116] | -0.007 [-0.007, -0.006] |
| Parallel − P | -0.360 [-0.504, -0.246] | -0.083 [-0.098, -0.068] | -0.001 [-0.002, -0.001] |
| A − A_T | -2.124 [-3.265, -1.196] | +0.446 [+0.307, +0.598] | +0.002 [+0.002, +0.003] |
| PA-TFM − Parallel | +19.438 [+19.103, +19.739] | +0.330 [+0.289, +0.372] | +0.008 [+0.007, +0.009] |
| MaskNet − Parallel(A_T+P) | +0.001 [+0.001, +0.001] | +0.002 [+0.001, +0.002] | +0.000 [+0.000, +0.000] |

解读：

- **A 的不可听性优于 P**：A 比 P 高 11.36 dB SNR，PESQ/STOI 也略高；Parallel 的 SNR 代价几乎全部来自 P（Parallel − P 仅 -0.36 dB）。
- **A_T 的 SNR 比 A 高 2.12 dB，但 PESQ 低 0.446**：两者不是单调关系；历史适配水印的频谱/感知分布更差，不能仅凭 SNR 判定质量更好。
- **PA-TFM 的 34.72 dB / PESQ 4.642 不代表可用性**：其默认掩码把残差压得很低，检测同时失败（见 §6）。
- **MaskNet_AT_P 与 Parallel_AT_P 几乎相同**：掩码接近 1，路由没有产生可测差异。

### 4.2 攻击后的质量

完整结果在 `tables/quality.csv` 与 `tables/attack_deltas.csv`；图：

![quality heatmaps](../../evidence/bench/formal30_analysis/figures/quality_heatmaps.png)

- **相对原始 clean**：GN20 对所有方法都造成大幅 PESQ 下降（clean 自身也降至 1.55），因为 20 dB 噪声本身占主导；因此该列不能单独解释为水印损伤。
- **相对 attacked clean**：可分离水印的边际损伤。A 在 MP3/OPUS/GN20/RS8/LP3400 下 PESQ 分别为 4.433/4.421/4.530/4.457/4.458，STOI ≥0.9945；P 为 4.318/4.346/4.472/4.401/4.400，STOI ≥0.9888；Parallel 为 4.247/4.272/4.433/4.317/4.316，STOI ≥0.9877。
- **LP3400 的端到端 SNR 下降最大**（A −17.23 dB、P −6.90 dB、PA-TFM −24.87 dB），因为低通直接削掉水印所在高频；但 A/P 的 PESQ 相对 attacked clean 几乎不降（A 4.458 vs NA 4.458），检测也稳定。这说明 **SNR vs 原信号会把“水印被滤除”误读为质量下降**，必须同时报告 vs attacked clean。
- **GN20 是唯一同时在检测和质量上造成实质退化的条件**；这与其加性噪声直接抬高检测不确定性一致。

![PESQ vs attacked clean](../../evidence/bench/formal30_analysis/figures/pesq_vs_attacked_clean.png)

---

## 5. 检测结果（原始分数，无阈值）

### 5.1 主分数 mean ± SD

| 方法 | NA | MP3 | OPUS | GN20 | RS8 | LP3400 |
|---|---:|---:|---:|---:|---:|---:|
| clean | 0.027 ± 0.033 | 0.029 ± 0.035 | 0.020 ± 0.024 | 0.011 ± 0.013 | 0.026 ± 0.033 | 0.026 ± 0.033 |
| A | 1.000 ± 0.000 | 1.000 ± 0.001 | 1.000 ± 0.001 | **0.499 ± 0.136** | 1.000 ± 0.000 | 0.999 ± 0.001 |
| A_T | 0.953 ± 0.018 | 0.953 ± 0.018 | 0.953 ± 0.018 | 0.943 ± 0.023 | 0.954 ± 0.017 | 0.954 ± 0.018 |
| P | 0.999 ± 0.005 | 0.998 ± 0.005 | 0.996 ± 0.015 | **0.644 ± 0.238** | 0.999 ± 0.005 | 0.999 ± 0.005 |
| Parallel_A_P | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.002 | **0.663 ± 0.192** | 1.000 ± 0.000 | 0.999 ± 0.004 |
| Parallel_AT_P | 1.000 ± 0.002 | 1.000 ± 0.002 | 0.999 ± 0.002 | 0.946 ± 0.026 | 1.000 ± 0.002 | 1.000 ± 0.002 |
| PA_TFM | 0.039 ± 0.053 | 0.044 ± 0.059 | 0.026 ± 0.027 | 0.016 ± 0.015 | 0.039 ± 0.053 | 0.040 ± 0.053 |
| MaskNet_AT_P | 1.000 ± 0.002 | 1.000 ± 0.002 | 0.999 ± 0.003 | 0.946 ± 0.026 | 1.000 ± 0.002 | 1.000 ± 0.002 |

![detection heatmaps](../../evidence/bench/formal30_analysis/figures/detection_heatmaps.png)

### 5.2 描述性计数（mean presence ≥0.5，非 TPR）

| 方法 | NA | MP3 | OPUS | GN20 | RS8 | LP3400 |
|---|---:|---:|---:|---:|---:|---:|
| clean | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 |
| A | 30/30 | 30/30 | 30/30 | 14/30 | 30/30 | 30/30 |
| A_T | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 |
| P | 30/30 | 30/30 | 30/30 | 23/30 | 30/30 | 30/30 |
| Parallel_A_P | 30/30 | 30/30 | 30/30 | 23/30 | 30/30 | 30/30 |
| Parallel_AT_P | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 |
| PA_TFM | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 | 0/30 |
| MaskNet_AT_P | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 | 30/30 |

> 0.5 只是 AudioSeal 常用 presence 参考点，**不是在本数据上校准的 1% FPR 阈值**。clean 的 0/30 只说明 30 条负样本中没有超过 0.5 的样本，不能推断 FPR≤1%。完整原始分数见 `tables/detection.csv`；全部 1,440 条记录在 `metrics.csv`。

### 5.3 攻击造成的分数变化（相对 NA，配对，10 说话人聚类 95% CI）

| 方法 | MP3 | OPUS | GN20 | RS8 | LP3400 |
|---|---:|---:|---:|---:|---:|
| A | -0.000 [-0.001, -0.000] | -0.000 [-0.001, -0.000] | **-0.501 [-0.559, -0.429]** | -0.000 [-0.000, -0.000] | -0.001 [-0.001, -0.001] |
| P | -0.000 [-0.001, +0.000] | -0.003 [-0.008, +0.000] | **-0.355 [-0.488, -0.240]** | +0.000 [+0.000, +0.000] | -0.000 [-0.000, +0.000] |
| Parallel_A_P | -0.000 [-0.000, +0.000] | -0.000 [-0.001, +0.000] | **-0.337 [-0.430, -0.246]** | -0.000 [-0.000, +0.000] | -0.001 [-0.002, +0.000] |
| A_T | +0.000 [-0.000, +0.001] | -0.000 [-0.001, +0.001] | -0.010 [-0.016, -0.004] | +0.001 [+0.000, +0.001] | +0.002 [+0.000, +0.003] |
| PA_TFM | +0.005 [+0.001, +0.009] | -0.013 [-0.025, -0.003] | -0.024 [-0.044, -0.007] | -0.000 [-0.001, +0.000] | +0.001 [-0.000, +0.002] |

**观察**：

- A/P/Parallel 对 MP3、OPUS、RS8、LP3400 的原始分数几乎不变；**GN20 是唯一大幅退化条件**。
- GN20 下 P 的退化（-0.355）小于 A（-0.501），但 A 仍提供强互补：OR 系统 23/30 ≥0.5，均值 0.663；相对 P 的增益有限，说明两通道受同一噪声影响，存在相关性。
- A_T 的 presence 对 GN20 只下降 0.010，但这是在其 payload 已失效前提下的 presence 行为，不能当作可用性优势。
- PA-TFM 在所有条件下均为低分；攻击甚至没有稳定的可检测信号可供“鲁棒性”讨论。
- 通道交叉响应（诊断）：A 的 A_T 通道在 A 变体上为 1.000（A_T 检测器能检测官方水印），而 A 通道在 A_T 变体上仅 0.455；P 变体在 A/A_T 通道上为 0.007/0.045。P 是独立训练的水印，但其检测器不是独立于本系统的第三方检测器。

![robustness retention](../../evidence/bench/formal30_analysis/figures/robustness_retention.png)

---

## 6. A_T payload 与 PA-TFM 诊断结果

### 6.1 A_T：presence 正常、payload 随机

| 条件 | A_T presence mean | A_T bit accuracy mean ± SD | 位窗全对 |
|---|---:|---:|---:|
| NA | 0.953 ± 0.018 | 0.544 ± 0.047 | 0/30 |
| MP3 | 0.953 ± 0.018 | 0.540 ± 0.053 | 0/30 |
| OPUS | 0.953 ± 0.018 | 0.538 ± 0.048 | 0/30 |
| GN20 | 0.943 ± 0.023 | 0.550 ± 0.064 | 0/30 |
| RS8 | 0.954 ± 0.017 | 0.552 ± 0.052 | 0/30 |
| LP3400 | 0.954 ± 0.018 | 0.508 ± 0.051 | 0/30 |

作为对照，官方 A 的 payload 位窗全对为 170/180（NA/MP3/OPUS/RS8/LP3400 各 30/30，GN20 20/30），GN20 下平均位准确率 0.9625 ± 0.0605。A_T 的 0.508–0.552 与随机猜测 0.5 一致。

根因已在 [`AT_PAYLOAD_DIAGNOSIS.md`](AT_PAYLOAD_DIAGNOSIS.md) 中通过组件互换定位为 **适配 decoder 的消息条件化崩塌**：编码器与 base 相同，消息处理器相对差约 0.73%，decoder 相对差 6.48%，历史训练没有位丢失。该问题不由本报告的攻击或采样率造成。**A_T 只能用于 presence 诊断，不能用于 payload/完整水印结论。**

![payload accuracy](../../evidence/bench/formal30_analysis/figures/payload_accuracy.png)

### 6.2 PA-TFM：高 SNR、低检测

| 指标 | 值 |
|---|---|
| SNR / PESQ / STOI（NA） | 34.72 dB / 4.642 / 0.9999 |
| 原始 A 通道分数（NA…LP3400） | 0.008–0.013 |
| 原始 P 通道分数（NA…LP3400） | 0.011–0.059 |
| 主分数（NA…LP3400） | 0.016–0.044 |
| mean presence ≥0.5 | 0/30（全部条件） |
| 默认掩码均值 | A=0.1126，P=0.0406，和=0.1532 |
| 默认掩码最大值（逐片段） | A 0.417–0.465，P 0.163–0.233 |

默认掩码对 A 分支平均只保留约 11% 幅度，对 P 分支约 4%；两路残差在 STFT 域被过度衰减，听感上接近原始音频（高 SNR），但检测器接收不到足够的水印能量。根因与边界见 [`PATFM_DIAGNOSIS.md`](PATFM_DIAGNOSIS.md)。**这是独立实现的默认配置失败，不是论文 PA-TFM 结果；调参变体也不能称为论文复现。**

### 6.3 MaskNet_AT_P：历史权重接近恒等

| 指标 | 值 |
|---|---|
| 掩码均值 | A=0.9980，P=1.0000 |
| 掩码范围（逐片段均值） | A 0.9979–0.9982，P ≈1.0 |
| 路由输出 − Parallel_AT_P 残差功率 | NA -68.5 dB；MP3 -35.1 dB；OPUS -7.4 dB；GN20/RS8/LP3400 ≈ -68.4 dB |
| 质量差 vs Parallel_AT_P | ΔSNR +0.001 dB，ΔPESQ +0.002 |
| 主分数差 vs Parallel_AT_P | 0.000 |

历史路由在当前输入上饱和到 1，输出几乎等同直接相加，**不能作为论文 MaskNet 的复现或消融证据**。OPUS 下残差差较大（-7.4 dB）但主分数仍与 Parallel_AT_P 相同。

![MaskNet saturation](../../evidence/bench/formal30_analysis/figures/masknet_saturation.png)

---

## 7. 图表清单

| 文件 | 内容 |
|---|---|
| `figures/quality_clean.png` | 各方法 clean SNR/PESQ/STOI 与聚类区间 |
| `figures/quality_heatmaps.png` | 方法 × 条件的端到端质量 |
| `figures/pesq_vs_attacked_clean.png` | 相对 attacked clean 的 PESQ |
| `figures/detection_heatmaps.png` | A/A_T/P 原始分数，方法 × 条件 |
| `figures/robustness_retention.png` | 检测保持率与质量保持率 |
| `figures/success_failure_counts.png` | 描述性 presence 计数与 payload 全对计数 |
| `figures/payload_accuracy.png` | A vs A_T 的 bit accuracy 与全对计数 |
| `figures/paired_effects_NA.png` | NA 下配对质量差与聚类 CI |
| `figures/masknet_saturation.png` | 历史 MaskNet 掩码与路由近恒等证据 |
| `figures/example_wave_spectrogram.png` | 单条样本的波形/频谱示例 |

所有图的 SHA256 在 `evidence/bench/formal30_analysis/figures.json`。

---

## 8. 限制与不可声称的结论

1. **无 TPR/FPR/阈值结论**：本实验不选阈值、不扫阈值、不报告 TPR@1%FPR。`≥0.5` 计数仅为原始分数的描述性统计；clean 的 0/30 不能证明 FPR≤1%，30 条正例也不能支撑 1% FPR 下的 TPR。
2. **样本量**：30 条正例来自 10 位说话人；`mean ± SD` 是片段级描述，推断性区间为 10 位说话人的聚类 bootstrap，分辨率有限。
3. **数据外部效度**：LibriSpeech dev-clean，不是论文的 test-clean + Common Voice；不能声称论文数据复现。
4. **攻击是模拟传输**：MP3/Opus 使用 libsndfile 默认参数，不是真实传输链，也不是论文未公开的配置；结论只对这些参数负责。
5. **P 不是独立检测器**：P 是 PerTh decoder confidence，论文意义上的独立检测器缺失；系统级 OR 只能作为 proxy 报告。
6. **A_T 不是论文主 A**：历史 step-600 适配权重，payload 已证实失效；presence 数字不能用于论证论文方法完整性。
7. **PA-TFM 是独立实现**：自选常数、默认掩码检测失败；不得把其数值与论文 PA-TFM 对比或宣称为改进。
8. **MaskNet 不可用**：论文 `MaskNet(A,P)` 权重不在当前发布中；`MaskNet_AT_P` 是历史路由，接近恒等，不得称为论文 MaskNet。
9. **无真实部署验证**：本实验不涉及浏览器/服务部署；PESQ/STOI 是客观指标，不是主观听测。
10. **负面结果保留**：GN20 退化、A_T payload 失败、PA-TFM 检测失败、MaskNet 近恒等均按原样报告，未删除或调参掩盖。

---

## 9. 复现

```bash
cd algorithms/a045

# 正式 30 条（支持断点续跑；同一 --out 重跑会跳过已完成样本）
./.venv/bin/python scripts/bench/run_formal.py \
  --out evidence/bench/formal30 --threads 4

# 分析（只读 formal30，写入独立目录）
./.venv/bin/python scripts/bench/analyze_formal.py \
  --run evidence/bench/formal30 \
  --out evidence/bench/formal30_analysis

# 校验
cd evidence/bench/formal30 && sha256sum -c checksums.sha256
cd ../formal30_analysis && sha256sum -c checksums.sha256
```

关键文件：

- 原始 run：`evidence/bench/formal30/{run.json,config.json,metrics.csv,run.log,checksums.sha256}`
- 逐样本：`evidence/bench/formal30/samples/test_*/{record.json,metrics.csv,audio/}`
- 分析：`evidence/bench/formal30_analysis/{summary.json,tables/,figures/,figures.json,checksums.sha256}`
- 环境：A045 venv，Python 3.10.12，torch 2.10.0+cpu，torchaudio 2.10.0+cpu，soundfile 0.12.1，pesq 0.0.4，pystoi 0.4.1，matplotlib 3.10.9；未修改 A095 环境。