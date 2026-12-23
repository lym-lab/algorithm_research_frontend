# A045 阈值迁移 pilot 报告（calibration_pilot）

生成时间：2026-11-21  
范围：30 条校准片段（30 位说话人）× 4 方法 × 6 条件 + 10 条测试正例 + 20 条测试负例 = **1,260 条记录**  
状态：**已完成；仅报告方向性 pilot 结果，不报告 1% FPR 下的 TPR，不构成论文式性能结论。**

> 后续确认（2026-11-22）：[GN20 确认实验报告](GN20_CONFIRMATION_REPORT.md) 在独立 30 正例/100 负例上复现了 P/GN20 的 TPR 损失（30/30 → 19/30），并发现 GN20 条件校准把 TPR 恢复到 30/30、FPR 从 0/100 升到 1/100；同一低阈值用于 Clean 时 FPR 为 11/100。H2 方向被确认，但不是无代价改进。本 pilot 的原有数据与结论未改动。

关联文档：

- [阈值迁移预注册设计](THRESHOLD_TRANSFER_DESIGN.md)
- [独立校准与系统级 Any-survival 设计](CALIBRATION_DESIGN.md)
- [方法身份核验](METHOD_IDENTITY.md)
- [30 条正式实验报告](FORMAL30_REPORT.md)

---

## 1. 结论摘要

1. **H2（TPR 损失）触发，但只有一个组合**：P 通道在 GN20 下，固定 clean 阈值 TPR 为 **0.600（6/10）**，条件 oracle TPR 为 **1.000（10/10）**，差 40 个百分点；clean 阈值 0.645346，GN20 oracle 阈值 0.088663。P 是 **PerTh decoder confidence**，不是独立检测器；该信号只能作为“阈值迁移方向存在”的 pilot 证据。
2. **H1（FPR 漂移）未触发**：没有任何方法的说话人聚类 bootstrap 下界 >1%。A_T 在 OPUS/LP3400 的原始 FPR 为 1/20（5%）和 2/20（10%），但聚类下界仍为 0；且 A_T payload 已确诊失效。
3. **H3（负样本分数位移）名义触发，但证据弱且方向混合**：仅 A_T/OPUS 的 KS=0.35、均值位移 +0.0337，但 p90 位移为 -0.0092；A_T 的 payload 为 0/180，不能作为可用系统结论。A 通道在 GN20 的 KS=0.45，但分数整体**下移**，不满足“向上漂移”的触发方向。
4. **H4（A/P 通道异质性）未触发**：GN20 下 A 与 P 的负样本分数都下移，KS 差 0.10、均值位移差 0.0425；本 pilot 没有观察到“通道漂移方向/幅度不同到足以移动 OR 最优点”的证据。
5. **固定 A 阈值为 0.031569，接近零**：它只是“30 条 clean 校准负样本的最大值之上”，**不是 0.5 检测工作点，也不是 1% FPR 阈值**。在这个宽松阈值下 A 的测试 TPR 在所有条件都是 10/10，**不能反推 A 的阈值迁移问题不存在**。
6. **Parallel_A_P 的 OR 在测试中 TPR 全为 1.000**：原因是 A 分支的 0.031569 阈值主导了 OR；这不证明系统级 OR 在真实 1% FPR 工作点下鲁棒。
7. **保守 CP 阈值不可行**：30 条校准负样本、0 FP 的单侧 95% CP 上界为 **0.0950 > α=0.01**，因此四个方法的 conservative 阈值均不可行。经验阈值只用于方向性 pilot。
8. **不能报告 1% FPR 对应的 TPR**：20 条测试负样本在 0 FP 时的 Wilson 95% 上界为 **0.161**；10 条测试正例在 10/10 时的 Wilson 下界仅 **0.722**。样本量不足以支撑部署级结论。
9. **是否扩大**：按预注册规则，H2 触发使“有条件扩大 Phase 1”成立；但触发只来自 P 代理通道、10 条测试正例，且未测试可部署的条件无关阈值。建议先由用户确认，再决定是否执行 300 校准 / 30 正 / 100 负的 Phase 1；**本报告不自行启动扩大实验**。

---

## 2. 协议与执行

### 2.1 预注册设置

| 项 | 实际值 |
|---|---|
| 校准片段 | 30 条，来自 30 位不同校准说话人（speaker round-robin，每人 1 条） |
| 测试正例 | 10 条，来自 10 位独立测试说话人（每人 1 条） |
| 测试负例 | 20 条，来自同一 10 位测试说话人（每人 2 条） |
| 方法 | A、A_T、P、Parallel_A_P |
| 条件 | NA、MP3、OPUS、GN20、RS8、LP3400 |
| 阈值 | 仅用校准集拟合；测试集只评估 |
| α | 0.01 |
| 统计 | Wilson 区间、说话人聚类 bootstrap、KS 描述性检验 |
| 判定 | H1–H4 预注册规则，任一触发才允许讨论扩大 |

### 2.2 执行与产物

| 项 | 值 |
|---|---|
| 采集耗时 | 770.5 s（约 12.8 min），4 threads |
| 记录 | 1,260 条；60 个片段；无重复 key、无非有限分数 |
| 采集配置 | `collect_meta.json`（含 manifest SHA256、环境） |
| 阈值与测试指标 | `thresholds.json` |
| 分析 | `summary.json`、2 张 CSV、3 张图、`analysis.md` |
| 校验 | `calibration_pilot/checksums.sha256`、`calibration_pilot_analysis/checksums.sha256` 全部通过 |
| 配置修正 | fit 阶段最初记录的是 argparse 默认 12/6/10；已改为从记录推导实际 30/10/20，并重新拟合、重新分析 |

> fit 阶段不读取测试标签来选阈值；`test_used_for_thresholds=false` 写入 `thresholds.json`。测试集的 10 条正例与 20 条负例在阈值冻结后才被评分。

---

## 3. 阈值

### 3.1 固定 clean 阈值（经验 0 FP）

| 方法 | 通道 | 阈值 | 校准 TPR | 校准 FPR |
|---|---|---|---:|---:|
| A | A | 0.031569 | 1.000 (30/30) | 0.000 (0/30) |
| A_T | A_T | 0.911582 | 1.000 (30/30) | 0.000 (0/30) |
| P | P | 0.645346 | 1.000 (30/30) | 0.000 (0/30) |
| Parallel_A_P | A 或 P | 0.031569 / 0.645346 | 1.000 (30/30) | 0.000 (0/30) |

**阈值口径**：

- 经验阈值 = 校准负样本最大值之上的最小候选，因此校准 FPR 必然为 0/30。
- 30 条负样本下，0 FP 的 95% CP 单侧上界为 **0.0950**；要 ≤0.01，必须至少约 299 条全 0 FP 的校准负样本。本 pilot 的 conservative 阈值全部不可行。
- A 的 0.031569 只比 clean 负样本最大值高一点；它把“几乎任何正样本”都判为通过。它不能与 AudioSeal 常用的 0.5 presence 参考点混为一谈。

### 3.2 条件 oracle（仅上界，不可部署）

| 条件 | A | A_T | P | Parallel_A_P |
|---|---:|---:|---:|---:|
| NA | 0.031569 | 0.911582 | 0.645346 | 0.031569 / 0.645346 |
| GN20 | 0.012510 | 0.520284 | 0.088663 | 0.012510 / 0.088663 |

- oracle 阈值在对应条件的校准集上拟合并达到 0 FP，**测试集不参与**；它只表示“如果接收端知道条件，可能达到的上界”。
- 条件 oracle 需要接收端知道或估计传输条件；本 pilot **没有**测试可部署的条件无关策略。

---

## 4. 测试结果（固定 clean 阈值）

### 4.1 FPR / TPR

| 条件 | 方法 | FPR | TPR | payload TPR |
|---|---|---:|---:|---:|
| NA | A | 0/20 | 10/10 | 1.000 |
| NA | A_T | 0/20 | 10/10 | 0.000 |
| NA | P | 0/20 | 10/10 | n/a |
| NA | Parallel_A_P | 0/20 | 10/10 | 1.000 |
| MP3 | A | 0/20 | 10/10 | 1.000 |
| MP3 | P | 0/20 | 10/10 | n/a |
| OPUS | A | 0/20 | 10/10 | 1.000 |
| OPUS | A_T | **1/20** | 10/10 | 0.000 |
| OPUS | P | 0/20 | 10/10 | n/a |
| GN20 | A | 0/20 | 10/10 | **0.700** |
| GN20 | P | 0/20 | **6/10** | n/a |
| GN20 | Parallel_A_P | 0/20 | 10/10 | **0.700** |
| RS8 | A / P / Parallel | 0/20 | 10/10 | 1.000 / n/a / 1.000 |
| LP3400 | A_T | **2/20** | 10/10 | 0.000 |
| LP3400 | A / P / Parallel | 0/20 | 10/10 | 1.000 / n/a / 1.000 |

未列出的组合均为 0/20 FPR、10/10 TPR；完整表见 `tables/test_metrics.csv` 与 `analysis.md`。

**区间（关键行）**：

- 0/20 FPR 的 Wilson 95% 区间为 **[0.000, 0.161]**；A_T OPUS 1/20 为 [0.009, 0.236]，LP3400 2/20 为 [0.028, 0.301]。
- 10/10 TPR 的 Wilson 95% 区间为 **[0.722, 1.000]**；P GN20 6/10 为 **[0.313, 0.832]**，说话人聚类区间 [0.300, 0.900]。
- A_T 的 OPUS/LP3400 FPR 说话人聚类区间分别为 [0.000, 0.150] / [0.000, 0.250]，下界均未超过 1%。

### 4.2 payload

- A 与 Parallel 在 NA/MP3/OPUS/RS8/LP3400 的 payload TPR 为 1.000；GN20 为 **0.700（7/10）**。
- A_T 的所有条件 payload TPR 为 **0.000**，与其 0/180 位窗全对的正式结论一致；A_T 的 payload 数字不是可用性指标。
- P 没有 payload 通道（decoder confidence 不输出 16 bit 判决），标记 n/a。

[![FPR heatmap](../../evidence/bench/calibration_pilot_analysis/figures/fpr_fixed.png)](../../evidence/bench/calibration_pilot_analysis/figures/fpr_fixed.png)

[![TPR fixed vs oracle](../../evidence/bench/calibration_pilot_analysis/figures/tpr_fixed_vs_oracle.png)](../../evidence/bench/calibration_pilot_analysis/figures/tpr_fixed_vs_oracle.png)

[![Negative score ECDF](../../evidence/bench/calibration_pilot_analysis/figures/negative_score_ecdf.png)](../../evidence/bench/calibration_pilot_analysis/figures/negative_score_ecdf.png)

---

## 5. 预注册假设检验

### 5.1 H1：固定阈值 FPR 漂移 —— 未触发

判定规则：至少一个条件下 FPR 点估计 >1%，且说话人聚类 bootstrap 95% 下界 >1%。

- A / P / Parallel 在所有条件的 FPR 均为 0/20。
- A_T 在 OPUS 为 1/20（5%）、LP3400 为 2/20（10%），但聚类下界均为 0；Wilson 下界分别为 0.009 和 0.028。
- **结论**：本 pilot 未观察到满足预注册门槛的 FPR 漂移。A_T 的原始计数不能升级为“FPR 漂移已确认”，因为样本太小、聚类下界为 0，且该分支 payload 失效。

### 5.2 H2：固定阈值 TPR 损失 —— 触发（仅 P/GN20）

判定规则：固定阈值 TPR 相对 clean 下降 >10 个百分点，且条件 oracle 与固定阈值 TPR 差 >10 个百分点。

| 方法 | 条件 | TPR NA | TPR fixed | TPR oracle | 相对 NA 下降 | oracle 增益 | 触发 |
|---|---|---:|---:|---:|---:|---:|---|
| P | GN20 | 1.000 | **0.600** | **1.000** | **0.400** | **0.400** | 是 |
| A | 全部 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 否 |
| A_T | 全部 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 否 |
| Parallel_A_P | 全部 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 否 |

**解读**：

- P 的 clean 正样本均值约 0.997，远高于 0.645 阈值；GN20 下 P 测试正例均值降至 0.632、p10 为 0.366，4/10 低于 0.645。
- GN20 下 P 负样本也大幅下移（均值 0.0072、最大值 0.0397），因此用 GN20 校准集拟合的 oracle 阈值 0.0887 可以在 0/30 校准 FP 下恢复 10/10 测试 TPR。
- 这是本 pilot 唯一具有实际方向的阈值迁移信号；但 P 不是独立检测器，10 条测试正例的 TPR 区间为 [0.313, 0.832]，且 oracle 需要条件信息，不能直接部署。

### 5.3 H3：负样本分数上移 —— 名义触发，但证据弱

判定规则：KS >0.2，且均值或 p90 向上移动。

| 通道 | 条件 | KS | 均值位移 | p90 位移 | 触发 |
|---|---|---:|---:|---:|---|
| A_T | OPUS | 0.350 | **+0.034** | -0.009 | 是（名义） |
| A_T | LP3400 | 0.200 | +0.091 | +0.290 | 否（KS 未严格 >0.2） |
| A | GN20 | 0.450 | -0.004 | -0.007 | 否（下移） |
| P | GN20 | 0.350 | -0.047 | -0.093 | 否（下移） |

- A_T/OPUS 的 KS 与均值位移满足脚本规则，但 p90 位移为负、FPR 仅 1/20、聚类下界为 0；这是**混合位移**，不足以说明负样本整体上移。
- A_T/LP3400 的均值与 p90 都明显上移（+0.091/+0.290），但 KS 恰为 0.200，没有严格超过预注册阈值；FPR 为 2/20。该行作为**边界观察**保留，不计入触发。
- A/P 在 GN20 的 KS 虽高（0.45/0.35），但方向是下移，符合噪声降低 presence/confidence 的预期。
- 检验未做多重比较校正；15 个通道×条件组合中出现 1 个名义触发并不罕见。

### 5.4 H4：A/P 通道异质性 —— 未触发

| 条件 | KS A | KS P | KS 差 | 均值位移 A | 均值位移 P | 触发 |
|---|---:|---:|---:|---:|---:|---|
| MP3 | 0.200 | 0.150 | 0.050 | -0.002 | -0.003 | 否 |
| OPUS | 0.250 | 0.200 | 0.050 | -0.002 | -0.022 | 否 |
| GN20 | 0.450 | 0.350 | 0.100 | -0.004 | -0.047 | 否 |
| RS8 | 0.100 | 0.050 | 0.050 | -0.001 | 0.000 | 否 |
| LP3400 | 0.200 | 0.050 | 0.150 | -0.000 | -0.000 | 否 |

- 最大 KS 差 0.15、最大均值位移差 0.0425，均低于预注册的 0.2 门槛。
- 两个通道在 GN20 下都下移；没有观察到“一个通道稳定、另一个通道漂移”的异质性。
- 因此本 pilot 不支持“用通道异质性驱动条件感知路由/阈值”的设计前提。

---

## 6. 综合解读

### 6.1 唯一的方向性发现：P 在 GN20 下的阈值迁移

P 的 clean 阈值在 GN20 下损失 40 个百分点 TPR，而用 GN20 校准数据得到的阈值可以恢复全部 10 条测试正例且保持 0/20 测试 FP。这满足 H2 的预注册门槛，说明“压缩/噪声导致 P 分数下移、固定 clean 阈值过严”这一方向值得进一步验证。

但必须同时看到：

- P 的“检测分数”是生成器 decoder confidence，不是独立检测器；它是否能代表真实检测器的阈值迁移，尚未验证。
- 只有 10 条测试正例；40 个百分点的点估计对应 95% 区间 [0.313, 0.832]，不确定性很大。
- GN20 oracle 阈值 0.0887 明显低于 clean 阈值 0.645；这不是一个小的校准偏移，而是分数分布整体重构。要判断它是否稳定，需要更多校准和测试片段。
- 条件 oracle 使用“已知条件”的校准集；真实接收端通常不知道是否经过 GN20。**本 pilot 没有测试可部署的条件无关阈值**，因此不能把 oracle 增益写成“可实现提升”。

### 6.2 为什么 A 的 TPR 没有下降

固定 A 阈值只有 0.031569，远低于 0.5。正式实验中 GN20 的平均 presence 为 0.499，但这是 30 条均值；在本 pilot 的 10 条测试正例中，每条的平均 presence 都高于 0.0316，所以 TPR 仍是 10/10。这个结果**不说明 A 的阈值迁移问题不存在**，只说明当前阈值太宽松，根本没有检验到 A 的真实工作点。

同样，Parallel OR 的 TPR 全为 1.000 是因为 A 分支的宽松阈值先通过；P 分支的 40 个百分点损失被 OR 掩盖。**不能据此声称“系统级 OR 对阈值迁移鲁棒”。**

### 6.3 FPR 与样本量

- 所有方法在测试集上的 FPR 点估计最高为 A_T/LP3400 的 10%，但聚类下界为 0；H1 未触发。
- 0/20 的 Wilson 上界是 0.161，远高于 0.01；即使 0 FP，也不能证明 FPR≤1%。
- 30 条校准负样本的 CP 上界为 0.0950，保守阈值不可行；本 pilot 的经验阈值不能用于部署声明。

### 6.4 结论边界

本 pilot 能支持的结论只有：

> 在本数据、本攻击参数与小样本下，P 通道在 GN20 下表现出方向性的固定阈值 TPR 损失；A、A_T、Parallel 未表现出满足预注册门槛的 TPR 损失；H1/H4 未触发；H3 仅有弱且混合的 A_T/OPUS 信号。

本 pilot **不能**支持：

- “阈值迁移已被证明是普遍问题”；
- “条件感知阈值能带来可部署提升”；
- “A 或 Parallel 对阈值迁移鲁棒”；
- 任何 1% FPR 下的 TPR、FPR 或论文式指标；
- 把 P 的 proxy 分数当作独立检测器结论。

---

## 7. 是否扩大 Phase 1

预注册规则：H1–H4 任一触发，才允许申请扩大；触发后仍不得在扩展前报告论文式指标。

- H2 触发（P/GN20），H3 名义触发（A_T/OPUS，证据弱），因此“有条件扩大”成立。
- 但扩大实验约需 300 校准 / 30 正 / 100 负、1.5–2 h CPU，属于用户要求“先确认”的高成本实验；**本报告不自动启动**。
- 若用户批准，建议的 Phase 1 最小改动：
  1. 校准负样本至少 300 条，使 0 FP 的 CP 上界 ≤1% 成为可能；
  2. 测试负样本至少 100 条，测试正例至少 30 条；
  3. 预注册主方法为 A（官方）与 P（proxy），A_T 仅 presence 诊断；
  4. 增加一个**条件无关**的候选阈值（例如跨条件保守阈值），与条件 oracle 对比，避免只报告不可部署的上界；
  5. 保留当前 pilot 的失败/边界结果，不删除 A_T、H1/H3/H4 的负面结论。
- 在用户确认前，创新分支停留在本 pilot，不训练、不调参、不改权重、不扩大。

---

## 8. 限制

1. **样本量小**：30 校准 / 10 测试正 / 20 测试负；10 位测试说话人。所有区间很宽。
2. **经验阈值非部署阈值**：0/30 校准 FP 只说明这 30 条没有超过阈值，不说明 FPR≤1%。
3. **保守 CP 不可行**：0/30 的 95% 上界 0.0950 > 0.01；没有保守阈值。
4. **P 是 proxy**：PerTh decoder confidence，不是独立检测器。
5. **A_T payload 失效**：A_T 的 presence/FPR 只能作诊断，不能作为可用系统。
6. **条件 oracle 不可直接部署**：需要知道条件，且用校准集拟合；不是接收端策略。
7. **攻击是模拟传输**：MP3/Opus 为 libsndfile 默认参数，不是真实链路或论文配置。
8. **KS 未做多重比较校正**：H3/H4 是描述性方向检验。
9. **单一数据源**：LibriSpeech dev-clean，10 位测试说话人；外部效度有限。
10. **无 1% FPR 工作点下的 TPR**：本报告任何数字都不是 1% FPR 工作点下的 TPR。

---

## 9. 产物与复现

```bash
cd algorithms/a045

# 采集（已完成；重跑会按 key 跳过已有记录）
./.venv/bin/python scripts/bench/run_calibration.py collect \
  --out evidence/bench/calibration_pilot \
  --methods A A_T P Parallel_A_P \
  --conditions NA MP3 OPUS GN20 RS8 LP3400 \
  --cal-limit 30 --test-pos-limit 10 --test-neg-limit 20 --threads 4

# 拟合（仅校准集；实际 split 大小从 records 推导）
./.venv/bin/python scripts/bench/run_calibration.py fit \
  --out evidence/bench/calibration_pilot \
  --methods A A_T P Parallel_A_P \
  --conditions NA MP3 OPUS GN20 RS8 LP3400 \
  --alpha 0.01 --bootstrap 2000

# 分析
./.venv/bin/python scripts/bench/analyze_calibration_pilot.py \
  --run evidence/bench/calibration_pilot \
  --out evidence/bench/calibration_pilot_analysis

# 校验
cd evidence/bench/calibration_pilot && sha256sum -c checksums.sha256
cd ../calibration_pilot_analysis && sha256sum -c checksums.sha256
```

产物：

- `evidence/bench/calibration_pilot/records.jsonl`：1,260 条原始分数与攻击元数据；
- `evidence/bench/calibration_pilot/collect_meta.json`：配置、环境、manifest SHA256；
- `evidence/bench/calibration_pilot/thresholds.json`：经验/保守/oracle 阈值与测试指标；
- `evidence/bench/calibration_pilot/analysis.md`：fit 阶段的可读表；
- `evidence/bench/calibration_pilot_analysis/summary.json`：H1–H4 与全部指标；
- `evidence/bench/calibration_pilot_analysis/tables/`：`test_metrics.csv`、`score_distributions.csv`；
- `evidence/bench/calibration_pilot_analysis/figures/`：FPR、TPR、负样本 ECDF；
- 日志：`evidence/bench/calibration_pilot_collect.log`、`_fit.log`、`_analysis.log`；
- 校验：两个目录各自的 `checksums.sha256`，均全部通过。