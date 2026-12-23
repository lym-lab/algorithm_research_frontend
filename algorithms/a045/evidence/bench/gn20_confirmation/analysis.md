# PerTh + GN20 阈值迁移确认实验

- 生成时间：2026-11-21T16:15:51.028969+00:00
- 测试正例/负例：30 / 100
- 测试说话人：10
- 校准正例/负例：30 / 30
- Pilot 已见测试子集：10 正例 / 20 负例（未参与阈值拟合）
- Pilot 未见敏感性子集：20 正例 / 80 负例

## 冻结阈值

| 方法 | Clean 阈值 | GN20 阈值 |
|---|---|---|
| P | P=0.645346 | P=0.088663 |
| Parallel_A_P | A=0.031569 / P=0.645346 | A=0.012510 / P=0.088663 |

阈值仅由 30 个校准片段的 P（及 Parallel 对照）分数拟合；测试分数在阈值写入 `frozen_thresholds.json` 后才读取。

## 主结果：PerTh P

| 场景 | 阈值 | 条件 | TP/正例 | TPR (Wilson 95%) | FP/负例 | FPR (Wilson 95%) | TPR cluster 95% | FPR cluster 95% |
|---|---|---|---:|---|---:|---|---|---|
| C1 Clean fixed on Clean | {'P': 0.6453455090522767} | NA | 30/30 | 1.000 [0.886, 1.000] | 0/100 | 0.000 [0.000, 0.037] | [1.000, 1.000] | [0.000, 0.000] |
| C2 Clean fixed on GN20 | {'P': 0.6453455090522767} | GN20 | 19/30 | 0.633 [0.455, 0.781] | 0/100 | 0.000 [0.000, 0.037] | [0.400, 0.833] | [0.000, 0.000] |
| C3 GN20 calibrated on GN20 | {'P': 0.08866347372531892} | GN20 | 30/30 | 1.000 [0.886, 1.000] | 1/100 | 0.010 [0.002, 0.054] | [1.000, 1.000] | [0.000, 0.030] |
| C4 GN20 calibrated on Clean | {'P': 0.08866347372531892} | NA | 30/30 | 1.000 [0.886, 1.000] | 11/100 | 0.110 [0.063, 0.186] | [1.000, 1.000] | [0.020, 0.220] |

### 配对差：C3（GN20 校准）− C2（Clean 固定）

- ΔTPR = +0.367，说话人 cluster 95% 区间 [0.167, 0.567]
- ΔFPR = +0.010，说话人 cluster 95% 区间 [0.000, 0.030]

若 ΔTPR 与 ΔFPR 同向上升，报告中必须表述为操作点代价，而不是无代价改进。

## Pilot 未见子集（敏感性）

| 场景 | TP/正例 | TPR | FP/负例 | FPR |
|---|---:|---:|---:|---:|
| Clean fixed on GN20 | 14/20 | 0.700 | 0/80 | 0.000 |
| GN20 calibrated on GN20 | 20/20 | 1.000 | 0/80 | 0.000 |

## ROC / AUC（PerTh P）

| 条件 | AUC | 说明 |
|---|---:|---|
| Clean | 1.0000 | C1 点位于该 ROC 上 |
| GN20 | 0.9997 | C2/C3 点位于该 ROC 上 |

## 分数分布统计（PerTh P）

| 场景 | 正例 mean / p10 / p50 / p90 | 负例 mean / p50 / p90 / max |
|---|---|---|
| C1 | 0.999 / 1.000 / 1.000 / 1.000 | 0.031 / 0.007 / 0.094 / 0.471 |
| C2 | 0.644 / 0.240 / 0.682 / 0.889 | 0.005 / 0.000 / 0.013 / 0.092 |
| C3 | 0.644 / 0.240 / 0.682 / 0.889 | 0.005 / 0.000 / 0.013 / 0.092 |
| C4 | 0.999 / 1.000 / 1.000 / 1.000 | 0.031 / 0.007 / 0.094 / 0.471 |

## 成功 / 失败案例

| 类别 | ID | 分数 P | clean 阈值决策 | GN20 阈值决策 | Pilot 见过 | 案例音频 |
|---|---|---:|---|---|---|---|
| success_pass_both | test:6313-66129-0033 | 1.000 | True | True | False | evidence/bench/gn20_confirmation/cases/audio/positive_6313-66129-0033_GN20.wav |
| success_pass_both | test:6313-76958-0021 | 0.972 | True | True | True | evidence/bench/gn20_confirmation/cases/audio/positive_6313-76958-0021_GN20.wav |
| success_pass_both | test:6313-66129-0029 | 0.945 | True | True | False | evidence/bench/gn20_confirmation/cases/audio/positive_6313-66129-0029_GN20.wav |
| recovered_by_gn20_threshold | test:6295-64301-0027 | 0.618 | False | True | True | evidence/bench/gn20_confirmation/cases/audio/positive_6295-64301-0027_GN20.wav |
| recovered_by_gn20_threshold | test:7850-286674-0005 | 0.617 | False | True | True | evidence/bench/gn20_confirmation/cases/audio/positive_7850-286674-0005_GN20.wav |
| recovered_by_gn20_threshold | test:6319-57405-0000 | 0.595 | False | True | False | evidence/bench/gn20_confirmation/cases/audio/positive_6319-57405-0000_GN20.wav |
| near_threshold_pass | test:7976-110124-0001 | 0.091 | False | True | False | evidence/bench/gn20_confirmation/cases/audio/positive_7976-110124-0001_GN20.wav |
| false_positive_gn20 | test_negative:5694-64038-0019 | 0.092 | False | True | True | evidence/bench/gn20_confirmation/cases/audio/negative_5694-64038-0019_GN20.wav |

## 次级对照：Parallel_A_P

| 场景 | TP/正例 | TPR | FP/负例 | FPR |
|---|---:|---:|---:|---:|
| Clean fixed on Clean | 30/30 | 1.000 | 2/100 | 0.020 |
| Clean fixed on GN20 | 30/30 | 1.000 | 0/100 | 0.000 |
| GN20 calibrated on GN20 | 30/30 | 1.000 | 6/100 | 0.060 |
| GN20 calibrated on Clean | 30/30 | 1.000 | 26/100 | 0.260 |

Parallel 配对差 C3−C2：ΔTPR +0.000 [0.000, 0.000]，ΔFPR +0.060 [0.020, 0.110]。

## 结论（由冻结阈值与测试计数自动生成）

- Clean 固定阈值在 Clean 上：TPR 1.000 (30/30)，FPR 0.000 (0/100)。
- Clean 固定阈值迁到 GN20：TPR 0.633 (19/30)，FPR 0.000 (0/100)；相对 Clean 的 TPR 变化 -0.367。方向与 Pilot 的 TPR 损失一致。
- GN20 校准阈值在 GN20 上：TPR 1.000 (30/30)，FPR 0.010 (1/100)；相对 Clean 固定阈值的 ΔTPR +0.367，ΔFPR +0.010。
- GN20 校准阈值反向用于 Clean：TPR 1.000，FPR 0.110 (11/100)；用于判断该阈值是否可无条件跨条件复用。

读数：GN20 校准把 TPR 点估计提高，同时 FPR 点估计也上升；这是阈值操作点代价，不是无代价改进。
读数：把 GN20 阈值直接用于 Clean 会使 FPR 点估计上升，说明改进来自条件特定校准，而不是单纯降低阈值。

## 解释边界

- 这不是论文官方阈值或部署验证；P 是 PerTh decoder confidence。
- 30 个校准负例的 0 FP 单侧 95% CP 上界为 0.0950，100 个测试负例的 0 FP 上界约 0.0295；**不声称 TPR@1%FPR**。
- 完整测试集包含 Pilot 已观察的 10 正例/20 负例；它们未参与阈值拟合，但确认实验并非完全未观察这些样本。
- GN20 仅一个 SNR-20 噪声实现；不外推到其他 SNR 或攻击组合。
- 若 FPR 同时上升，必须报告为阈值操作点代价；不能宣称无代价改进。
