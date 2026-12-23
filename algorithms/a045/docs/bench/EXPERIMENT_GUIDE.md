# A045 实验文档：数据、运行、产物与校验

本文件是 A045 复现实验的操作文档，回答“用了什么数据、怎么跑、产物在哪、如何校验、哪些结论不能下”。结果解读见 [FORMAL30_REPORT.md](FORMAL30_REPORT.md)，方法身份见 [METHOD_IDENTITY.md](METHOD_IDENTITY.md)。

---

## 1. 实验范围

| 实验 | 目的 | 状态 |
|---|---|---|
| smoke | 管线、分数方向、质量指标、攻击可运行性 | DONE（5 条，`evidence/bench/smoke/`） |
| A_T payload 诊断 | 解释 presence 正常但 16 bit payload 近随机 | DONE（`docs/bench/AT_PAYLOAD_DIAGNOSIS.md`） |
| PA-TFM 诊断 | 解释高 SNR、低检测 | DONE（`docs/bench/PATFM_DIAGNOSIS.md`） |
| formal30 | 30 条真实语音上的质量、检测、鲁棒性基础实验 | DONE（`evidence/bench/formal30/`） |
| threshold pilot | 固定 clean 阈值在传输条件下的 FPR/TPR 漂移与阈值迁移 | DONE（`evidence/bench/calibration_pilot/`；报告 `THRESHOLD_TRANSFER_PILOT.md`） |
| GN20 confirmation | PerTh P + GN20 的阈值迁移确认（Parallel 对照） | DONE（`evidence/bench/gn20_confirmation/`；报告 `GN20_CONFIRMATION_REPORT.md`） |

所有实验都**不训练模型、不修改作者权重、不在测试集上调阈值**。

---

## 2. 数据与划分

### 2.1 来源

- 语料：LibriSpeech dev-clean（OpenSLR SLR12，CC BY 4.0）。
- 本地清单：`data/bench/manifest.json`（只读引用 A095 已下载的 parquet；不修改 A095）。
- 音频：16 kHz、单声道；测试集 30 条来自 10 位独立测试说话人（每人 3 条）。
- 校准集：30 位不同说话人、300 条负样本；与测试说话人无交集。校准说话人来自 A095 评测集，但其 A095 评测语句已排除。

### 2.2 三类样本

| 角色 | 数量 | 用途 |
|---|---|---|
| 测试正例 | 30（10 说话人 ×3） | 正式实验；pilot 只用其中 10 条（每人 1 条） |
| 测试负例 | 100（10 说话人 ×10） | 正式实验暂未使用；pilot 只用 20 条（每人 2 条） |
| 校准负例 | 300（30 说话人 ×10） | 阈值拟合；pilot 只用 30 条（每人 1 条） |

> 30 条正例和 pilot 的 20 条负例都不足以估计 1% FPR；不得将任何计数写成 1% FPR 工作点下的 TPR。

### 2.3 数据校验

`data/bench/manifest.json` 的 SHA256 记录在 `evidence/bench/checksums.sha256`。每条样本的 WAV SHA256 记录在其 `record.json` 的 `sample.wav_sha256`，用于确认输入未被替换。

---

## 3. 变体与检测器

| 变体 | 构造 | 检测通道 |
|---|---|---|
| `clean` | 原始音频，不加水印 | A/A_T/P 作为负对照 |
| `A` | 官方 AudioSeal 残差 | A presence、A bit accuracy |
| `A_T` | 历史 step-600 适配残差（constrain + power cap） | A_T presence、A_T bit accuracy（诊断） |
| `P` | PerTh 残差 | P decoder confidence |
| `Parallel_A_P` | `x + δ_A + δ_P` | max(A,P) |
| `Parallel_AT_P` | `x + δ_A_T + δ_P` | max(A_T,P) |
| `PA_TFM` | 本项目 Eq.4 实现，默认常数 | max(A,P)；诊断 |
| `MaskNet_AT_P` | 历史路由器 `x + m_A·δ_A_T + m_P·δ_P` | max(A_T,P)；诊断 |

所有残差从同一份 16 kHz 输入构造；`clean`、`A`、`P` 等变体的比较是同一片段配对比较。

### 3.1 分数定义

- `presence`：AudioSeal 检测器 presence 输出在所有时间窗上的均值，范围 [0,1]。
- `A_bit_acc` / `A_T_bit_acc`：检测器逐窗 16 bit 判决与固定消息 `1010000001000101` 的平均一致率。**“位窗全对”要求所有窗口所有 bit 均正确**，是严格指标，不等同于把窗口聚合后再做一次 16 bit 判决。
- `P`：PerTh `get_watermark(..., round=False)` 的原始 decoder confidence。
- 主分数：方法所用通道的最大值；仅用于描述，**不是系统级 1% FPR 判决**。

---

## 4. 攻击实现与参数

攻击实现在 `scripts/bench/common.py:attack`：

| 条件 | 实现 | 关键参数 |
|---|---|---|
| `NA` | 恒等 | — |
| `MP3` | libsndfile / libmp3lame 默认 VBR | 实际约 41.5–52.1 kbps；不是论文配置 |
| `OPUS` | OGG/OPUS 默认 | 实际约 26.5–29.2 kbps；不是论文配置 |
| `GN20` | 高斯噪声，按片段 RMS 缩放至 20 dB SNR | 每条片段种子 `20261121 + clip_index`；同一片段所有变体共享噪声 |
| `RS8` | 16k → 8k → 16k | 中间采样率 8 kHz |
| `LP3400` | `torchaudio.functional.lowpass_biquad` | cutoff 3,400 Hz |

所有攻击后波形裁剪到 [-1,1]；`clip_fraction` 记录在 `attack_meta` 与 `metrics.csv`。

---

## 5. formal30：运行与分析

### 5.1 运行

```bash
cd algorithms/a045
./.venv/bin/python scripts/bench/run_formal.py \
  --out evidence/bench/formal30 --threads 4
```

- 默认 30 个测试 ID、8 变体、6 条件；要求必须包含 `NA` 与 `clean`。
- `--save-audio all`（默认）保存全部 1,440 个 WAV；`none` 只保存记录。
- 可断点续跑：已有 `record.json` 的样本会跳过；`config.json` 的签名与已有 run 不一致时拒绝混写。
- 每个样本独立记录：元数据、16 个变体×条件分数、质量、攻击元数据、音频路径、耗时。
- 任何样本级异常会被捕获并写入 `run.json.failures`；不会用空值静默替代。

### 5.2 产物结构

```text
evidence/bench/formal30/
  config.json            # IDs、变体、条件、运行参数
  run.json               # 计数、完成/缺失 ID、失败、计时、final_success
  run.log                # 逐样本/条件日志
  metrics.csv            # 1,440 行汇总
  samples/<safe_id>/
    record.json          # 完整记录
    metrics.csv          # 该样本的 48 行
    audio/<variant>/<condition>.wav
  checksums.sha256       # 除自身外的全部文件
```

### 5.3 分析

```bash
./.venv/bin/python scripts/bench/analyze_formal.py \
  --run evidence/bench/formal30 \
  --out evidence/bench/formal30_analysis
```

分析器只读原始 run，输出独立目录：

- `summary.json`：质量、检测、配对差、攻击差、成功计数、payload、PA-TFM/MaskNet 诊断、攻击元数据；
- `tables/`：`quality.csv`、`detection.csv`、`attack_deltas.csv`、`paired_effects_NA.csv`、`success_counts.csv`、`payload_detail.csv`、`masknet_router.csv`；
- `figures/`：10 张图，SHA256 在 `figures.json`；
- `analysis.md`、`checksums.sha256`。

统计口径：

- clean 质量与配对差使用 **说话人聚类 bootstrap**（10 位测试说话人，2,000 次）；
- attacked 条件的检测差值使用同一聚类 bootstrap；
- 表中的 mean/SD 是片段级描述，不应当作总体推断；
- 不计算阈值化 TPR/FPR。

### 5.4 本次运行核对

- 30/30 成功，1,440 行，`failures=[]`，`final_success=true`；
- 配置签名 `6bf2381ac5cfc388946a71d3ead6401fcfa8c1919c4938d1a29dd6d9e023b7d5`；
- 原始 checksums 1,504 项、分析 checksums 全部通过；
- 运行耗时 1,269.09 s，单样本均值 42.18 s。

---

## 6. 阈值迁移 pilot

### 6.1 预注册设计

见 [THRESHOLD_TRANSFER_DESIGN.md](THRESHOLD_TRANSFER_DESIGN.md) §10：

- 校准：30 条原始片段（30 位说话人 ×1，按说话人轮转）；
- 测试正例：10 条（10 位测试说话人 ×1）；
- 测试负例：20 条（10 位测试说话人 ×2）；
- 方法：A、A_T、P、Parallel_A_P；
- 条件：NA、MP3、OPUS、GN20、RS8、LP3400；
- α=0.01；
- 阈值只用校准说话人拟合；测试只评估一次，不参与阈值选择；
- 证伪条件：H1–H4 全不成立时，只报告“pilot 未观察到足够漂移”，不宣称阈值迁移不存在。

### 6.2 运行

```bash
./.venv/bin/python scripts/bench/run_calibration.py collect \
  --out evidence/bench/calibration_pilot \
  --methods A A_T P Parallel_A_P \
  --conditions NA MP3 OPUS GN20 RS8 LP3400 \
  --cal-limit 30 --test-pos-limit 10 --test-neg-limit 20 \
  --threads 4

./.venv/bin/python scripts/bench/run_calibration.py fit \
  --out evidence/bench/calibration_pilot \
  --methods A A_T P Parallel_A_P \
  --conditions NA MP3 OPUS GN20 RS8 LP3400 \
  --alpha 0.01 --bootstrap 2000

./.venv/bin/python scripts/bench/analyze_calibration_pilot.py \
  --run evidence/bench/calibration_pilot \
  --out evidence/bench/calibration_pilot_analysis
```

### 6.3 已执行结果（2026-11-21）

- 采集 60 个片段 / 1,260 条记录，770.5 s；阈值只用校准说话人，测试只评一次；两个目录的校验和通过。
- 固定 clean 阈值：A 0.031569、A_T 0.911582、P 0.645346、Parallel OR 0.031569/0.645346；校准 TPR 30/30、FPR 0/30。
- H2 仅在 P/GN20 触发：固定阈值 TPR 0.600（6/10），oracle 1.000（10/10）；P 是 proxy，区间 [0.313, 0.832]。
- H1、H4 未触发；H3 仅 A_T/OPUS 名义触发（KS 0.35，均值 +0.034、p90 -0.009，方向混合）。
- 30 条校准负例的 0 FP 单侧 CP 95% 上界 0.0950 > 0.01，保守阈值不可行；不报告 1% FPR 工作点下的 TPR。
- 未启动 Phase 1 扩大实验；详细报告见 [THRESHOLD_TRANSFER_PILOT.md](THRESHOLD_TRANSFER_PILOT.md)。

### 6.4 产物

- `collect_meta.json`：抽样、配置、环境、清单 SHA；
- `records.jsonl`：每行一个 `split|role|id|method|condition`，可断点续跑；
- `thresholds.json`：经验/保守阈值、条件 oracle、测试指标；
- `analysis.md`：fit 阶段的可读摘要；
- `calibration_pilot_analysis/`：summary、`test_metrics.csv`、`score_distributions.csv`、3 张图、`analysis.md`、校验和。

### 6.5 解释限制

- n=30 校准负例时，单侧 CP 95% 上界在 0 FP 时约 9.5%，**1% 的保守阈值不可行**；经验阈值仍有 0 FP 但置信度有限。pilot 报告必须明确这一点。
- n=20 测试负例时，任何 FPR 点估计都很粗；0/20 的 Wilson 95% 上界约 16.1%。
- pilot 只用于判断是否值得扩大规模，不用于正式宣称。

---

## 6b. GN20 阈值迁移确认实验

### 6b.1 设计

见 [GN20_CONFIRMATION_DESIGN.md](GN20_CONFIRMATION_DESIGN.md)：

- 校准：30 条片段（30 位校准说话人 ×1），只用于拟合阈值；
- 测试正例：30 条（10 位测试说话人 ×3）；
- 测试负例：100 条（同一 10 位测试说话人 ×10）；
- 方法：P（主）、Parallel_A_P（次级对照）；
- 条件：Clean（NA）、GN20；
- 阈值：Pilot 的 P Clean/GN20 与 Parallel 阈值逐位复现并冻结，`test_used_for_fit=false`；
- 测试集只评分一次；Pilot 已见 10 正/20 负未参与拟合，另报未见 20/80 子集。

### 6b.2 运行

```bash
./.venv/bin/python scripts/bench/run_gn20_confirmation.py audit
./.venv/bin/python scripts/bench/run_gn20_confirmation.py fit
./.venv/bin/python scripts/bench/run_gn20_confirmation.py evaluate --include-parallel
./.venv/bin/python scripts/bench/run_gn20_confirmation.py analyze --include-parallel
```

### 6b.3 已执行结果（2026-11-22）

- 520 条测试记录，evaluate 142.7 s，0 失败、0 重复、0 非有限分数。
- P：C1 Clean→Clean 30/30、FPR 0/100；C2 Clean→GN20 **19/30 = 0.633**、FPR 0/100；C3 GN20→GN20 **30/30**、FPR **1/100**；C4 GN20→Clean 30/30、FPR **11/100**。
- C3−C2 配对差：ΔTPR **+0.367** [0.167, 0.567]，ΔFPR **+0.010** [0.000, 0.030]。
- GN20 AUC 0.9997；最低通过正例 0.090654 仅高于阈值 0.00199，唯一 FP 0.091968 高于该正例 0.00131。
- 结论：条件校准恢复 TPR，但 FPR 同时上升，不是无代价改进；低阈值不能无条件用于 Clean；不声称 TPR@1%FPR。
- 详细报告：[GN20_CONFIRMATION_REPORT.md](GN20_CONFIRMATION_REPORT.md)。

### 6b.4 产物

- `split_audit.json`：数据分离、Pilot 重叠、阈值来源审计；
- `frozen_thresholds.json`：冻结阈值与设计/manifest 哈希；
- `calibration_scores.csv`：180 条校准分数；
- `test_scores.jsonl` / `test_scores.csv`：520 条测试记录；
- `metrics.json`、`analysis.md`：完整指标、区间、ROC、分数统计；
- `cases/`：8 条案例 CSV 与 GN20 音频；
- `figures/`：5 张图；
- `run_meta.json`：命令、环境、耗时、协议修正；
- `aborted_pre_protocol_fix/`：修正前部分输出（仅审计留痕）。

### 6b.5 解释限制

- 30 条校准负例的 0 FP 单侧 95% CP 上界 0.0950；100 条测试负例 0 FP 的上界约 0.0295；C3 的 1/100 FPR Wilson 上界 0.054。**不能声称 TPR@1%FPR。**
- P 是 decoder confidence proxy；不评估 payload/音质；单一 GN20 噪声实现；10 位测试说话人，不能外推到其他语料。

---

## 7. 诊断实验

### 7.1 A_T payload

脚本与证据：

- `scripts/bench/diagnose_at_payload.py`
- `evidence/bench/diagnostics/`（JSON/摘要）
- 报告：[AT_PAYLOAD_DIAGNOSIS.md](AT_PAYLOAD_DIAGNOSIS.md)

结论：适配 decoder 的消息条件化崩塌；编码器与 base 相同；A_T 只能 presence 诊断。

### 7.2 PA-TFM

- `scripts/bench/diagnose_patfm.py`
- 报告：[PATFM_DIAGNOSIS.md](PATFM_DIAGNOSIS.md)

结论：默认掩码过度衰减；高 SNR 不代表检测能力；独立实现不是论文结果。

### 7.3 MaskNet(A,P) 独立重实现（Phase 0/1/1b）

**身份**：本项目独立实现的 11,090 参数 1D-CNN 路由器，seed 123；不是作者官方 MaskNet，不加载历史 `masknet.pt`。只训练路由器，官方 AudioSeal/PerTh 全部冻结。

**Phase 0/1**：

- 脚本：`scripts/bench/train_masknet_phase01.py`、`scripts/bench/analyze_masknet_phase01.py`
- 协议/报告：[MASKNET_PHASE01_PROTOCOL.md](MASKNET_PHASE01_PROTOCOL.md)、[MASKNET_PHASE01_REPORT.md](MASKNET_PHASE01_REPORT.md)
- 证据：`evidence/bench/masknet_phase01/`
- 结果：400/400 步，训练 321.6 s + 评测 201.4 s；`m_A=0.99997`、`m_P=0.000206`；P public 配对下界 −0.9953；Level 0。

**Phase 1b**：

- 脚本：`scripts/bench/run_masknet_phase1b.py`、`scripts/bench/analyze_masknet_phase1b.py`
- 协议/报告：[MASKNET_PHASE1B_PROTOCOL.md](MASKNET_PHASE1B_PROTOCOL.md)、[MASKNET_PHASE1B_REPORT.md](MASKNET_PHASE1B_REPORT.md)
- 研究章节：[MASKNET_RESEARCH_CHAPTER.md](MASKNET_RESEARCH_CHAPTER.md)
- 证据：`evidence/bench/masknet_phase1b/`
- 结果：H2/H3 成立、H1 不成立；81 点扫描 3 个 clean 可行点，选 `(0.75,0.875)` 但是常数掩码；五变体各 300 步，`det_norm` 仅 S3 失败（A 均值 0.94974 > 0.90），其余 S1/S2/S4/S5/S6 全过；无变体通过 S1–S6。

**正式判定**：`PHASE1B_NEGATIVE_STOP_MASKNET_TRAINING_RESEARCH`。未启动 Phase 2/3；训练音频 0.5416 h vs 论文约 100 h。**不得称为论文 MaskNet 复现或自适应路由有效。**

---

## 8. 校验和与完整性

- 原始 run：`cd evidence/bench/formal30 && sha256sum -c checksums.sha256`
- 分析：`cd evidence/bench/formal30_analysis && sha256sum -c checksums.sha256`
- pilot 原始记录：`cd evidence/bench/calibration_pilot && sha256sum -c checksums.sha256`
- pilot 分析：`cd evidence/bench/calibration_pilot_analysis && sha256sum -c checksums.sha256`
- GN20 确认实验：`cd evidence/bench/gn20_confirmation && sha256sum -c checksums.sha256`
- MaskNet Phase 0/1：`cd evidence/bench/masknet_phase01 && sha256sum -c checksums.sha256`
- MaskNet Phase 1b：`cd evidence/bench/masknet_phase1b && sha256sum -c checksums.sha256`
- MaskNet 阶段 11 封存包：`cd evidence/bench/masknet_phase1b && sha256sum -c archive/phase01_files.sha256`
- MaskNet 最终封存：`cd evidence/bench/masknet_final_seal && sha256sum -c checksums.sha256`
- 全局证据索引：`evidence/bench/checksums.sha256`（包含清单、脚本、报告与各 run 的校验和文件；不做大音频重复哈希）

校验和用于证明“报告中的数字对应这些文件”，不证明结果的外部有效性。

---

## 9. 常见问题

**Q：为什么 A_T presence 很高但 payload 全错？**  
A：presence 头与消息 decoder 是不同输出；适配 decoder 的消息条件化已经崩塌。详见 A_T 诊断报告。

**Q：为什么 P 的 SNR 只有约 15.6 dB，却仍可用？**  
A：SNR 是残差功率的客观度量；PerTh 的感知分布与 AudioSeal 不同。PESQ/STOI 与检测结果需一起看，且 P 只是 proxy。

**Q：为什么 GN20 下 A 的 presence 只有 0.499，而 A_T 仍有 0.95？**  
A：这是两个不同检测器的响应，不可直接比较；A_T 的 payload 已失效，presence 不能当作可用性优势。

**Q：为什么 PA-TFM 的 SNR 最高但检测为 0？**  
A：默认掩码把两路残差压得过小；听感接近原声，但检测器收不到水印。详见 PA-TFM 诊断。

**Q：能否从 0/30 说 FPR≤1%？**  
A：不能。30 条负例的零误报 95% 上界约 11.4%，远高于 1%；需要独立的大规模负样本校准。

**Q：能否把 `masknet_at_p` 当作论文 MaskNet？**  
A：不能。它是历史路由权重，掩码接近 1；论文 `MaskNet(A,P)` 权重未提供。

---

## 10. 边界

- **不训练、不微调、不修改作者官方 AudioSeal/PerTh 生成器或检测器**；唯一训练过的是本项目独立重实现的 11,090 参数 MaskNet 路由器 pilot（Phase 0/1/1b），且该训练已在预注册规则下判负停止；
- 不在测试集上选阈值；MaskNet 的 S1–S6 在训练前冻结，未事后修改；
- 不把单条样例或 30 条样本写成论文数值复现；
- 不把历史 `MaskNet_AT_P` 写成论文 MaskNet，不把独立路由器写成作者官方方法；
- 不创建 PR、不做小组最终提交、不开放公网端口；
- 不修改 A095 环境与项目文件。