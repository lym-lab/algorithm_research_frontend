# PerTh + GN20 阈值迁移确认实验：预注册设计

- 实验编号：A045-GN20-CONF-1
- 设计冻结时间：2026-11-22（在任何确认测试评分之前）
- 关系：Pilot `THRESHOLD_TRANSFER_PILOT.md` 的定向确认，不是全方法/全条件复跑
- 主方法：PerTh（P，decoder confidence，不是独立检测器）
- 对照：Parallel_A_P（仅作次级对照）
- 条件：Clean（NA）与 GN20
- 约束：CPU；不训练；不修改权重；不覆盖既有证据；不创建 PR；不影响 A095

---

## 1. 背景与确认目标

Pilot 在 10 个测试正例/20 个测试负例上发现：P 的 Clean 固定阈值在 GN20 下保留 TPR 0.600（6/10），而 GN20 校准阈值可将该子集恢复到 1.000（10/10）。该现象只来自一个小测试子集，尚不足以确认。

本实验在**同一独立测试说话人集合的完整样本池**（30 正例、100 负例）上冻结阈值后一次性评估，回答：

1. Pilot 的 P + GN20 TPR 损失能否在 30 个测试正例上复现？
2. 使用 GN20 校准阈值后，TPR 是否提高？
3. 提高是否伴随测试 FPR 上升？若是，必须如实报告为操作点代价。
4. Parallel_A_P 是否出现同方向现象（次级、探索性）？

---

## 2. 数据与分离口径

### 2.1 校准数据（只用于拟合阈值）

- 来自 Pilot 预注册的 30 个校准片段、30 个校准说话人（A095 evaluation speakers）。
- 每个片段同时提供：
  - 30 条 P 正例分数（NA、GN20）；
  - 30 条未水印负例分数（NA、GN20）；
  - Parallel_A_P 的 A/P 两路分数（仅对照）。
- 阈值拟合只读取 `split=cal` 记录；不读取任何 `split=test` 记录或其分数。

### 2.2 最终测试数据（只用于冻结后评估）

- 30 条正例：10 个独立测试说话人 ×3 条，来自 `data/bench/test` 与 `formal30` 的 P/Parallel 水印音频。
- 100 条负例：同一 10 个测试说话人 ×10 条，来自 `data/bench/test_negative`。
- 校准与测试的说话人、话语 ID、源音频 SHA-256 均不相交。
- Pilot 已经在测试侧看过 10 条正例与 20 条负例；它们**没有参与任何阈值拟合**，但并非“从未被观察”。因此：
  - 主分析使用完整 30/100；
  - 额外报告 Pilot 未见子集（20 正例/80 负例）作为敏感性分析；
  - 不把完整测试集描述为“从未被任何前序分析观察过”。

### 2.3 数据来源固定

- 负例源音频：`data/bench/manifest.json`，逐一校验 `wav_sha256`。
- 正例音频：`evidence/bench/formal30/samples/<id>/audio/P/NA.wav` 与 `.../Parallel_A_P/NA.wav`，逐一校验 `record.json` 中的音频 SHA-256。
- 校准分数：`evidence/bench/calibration_pilot/records.jsonl` 与 `thresholds.json`，只取 `split=cal`。
- 全部输入文件的 SHA-256 写入 `split_audit.json` 与 `frozen_thresholds.json`。

---

## 3. 阈值规则（先冻结，后测试）

- 目标经验 FPR：α = 0.01（与 Pilot 一致）。
- 单通道 P：
  - 候选阈值来自校准负例分数；
  - 在校准集上最大化 TPR，约束为经验 FPR ≤ α；
  - 平局时依次取更小 FPR、更大阈值。
- Parallel_A_P：
  - 两通道 A、P 的 OR；
  - 使用同一规则在二维候选上搜索。
- 分别拟合：
  - `tau_clean`：校准 NA；
  - `tau_gn20`：校准 GN20。
- 预期复核值（Pilot 已得，允许浮点末位差异）：
  - P `tau_clean` = 0.6453455090522767
  - P `tau_gn20` = 0.08866347372531892
- 若重新拟合与上述值不一致，停止评估并排查；不得根据测试结果改阈值。
- 不使用保守 CP 阈值：30 个校准负例下 0 FP 的单侧 95% CP 上界为 0.0950 > 0.01，保守阈值不可行。该事实本身写入报告。

---

## 4. 测试评分与冻结流程

1. `fit` 阶段：读取校准记录，写入 `frozen_thresholds.json`，记录校准 ID、规则、输入 SHA、`test_used_for_fit=false`。
2. `evaluate` 阶段：读取冻结文件后才加载测试音频；拒绝缺失/不一致的冻结文件。
3. 测试评分：
   - P 正例：直接读取 `formal30` 的 P/NA 音频；Clean 分数在该音频上计算；GN20 分数在施加确定性噪声后计算。
   - P 负例：Clean 分数在源音频上计算；GN20 分数在噪声后计算。
   - Parallel 正例：读取 `Parallel_A_P/NA` 音频，按同一流程评分。
   - Parallel 负例：使用**未水印源音频**；Parallel 对照复用同一干净音频上的 A/P 两路分数。负例不是 A+P 水印音频。
   - 协议修正记录（2026-11-22，负例评分前）：初稿误写为“现场构造 A+P 水印音频作为 Parallel 负例”。该做法会把负例变成正例，已改为未水印源音频；修正时尚未产生任何负例测试分数。
4. GN20 噪声种子（预注册、与分数无关）：
   - 正例：`20261121 + formal30_sample_index`（0–29）。
   - 负例：`20261121 + 1000 + manifest_index`（1000–1099）。
   - 每条记录保存 seed、SNR、clip fraction。
5. 不重训、不调权重、不根据测试结果改变阈值或种子。

---

## 5. 评估指标与分析

### 5.1 主分析（P）

| 场景 | 阈值 | 测试条件 | 用途 |
|---|---|---|---|
| C1 | `tau_clean` | Clean | 基线 |
| C2 | `tau_clean` | GN20 | 阈值迁移损失 |
| C3 | `tau_gn20` | GN20 | GN20 校准后的操作点 |
| C4 | `tau_gn20` | Clean | 反向诊断 |

- 报告 TP/FP、TPR/FPR、Wilson 95% 区间、10 个测试说话人的 cluster bootstrap 95% 区间。
- 配对比较 C3 vs C2：同一测试样本上的 ΔTPR、ΔFPR，以及说话人 cluster bootstrap 区间。
- 明确区分“检测率提高”和“操作点代价”；若 FPR 上升，不称无代价改进。
- 绘制 ROC（P，GN20 与 Clean）、分数分布/ECDF、阈值对比、成功/失败案例。
- 逐样本 CSV 包含分数、两个阈值、两种决策、seed、音频路径/SHA、Pilot 是否见过。

### 5.2 次级分析（Parallel_A_P）

- 同一四场景框架，仅作方向性对照；不扩大为全方法结论。
- 若时间/数据不支持，保持“未执行对照”并在报告中说明，不用其他条件替代。

### 5.3 案例

- 成功：GN20 下高于 `tau_gn20` 的正例。
- 阈值恢复：低于 `tau_clean` 但高于 `tau_gn20` 的正例。
- 失败：低于 `tau_gn20` 的正例（若有）。
- 假阳性：高于 `tau_gn20` 的负例（若有）。
- 保存代表性案例音频与逐样本表；案例只用于解释，不参与选阈值。

---

## 6. 统计边界（预注册）

- 100 个测试负例在 0 FP 时的单侧 95% CP 上界约为 0.0295；**不能**据此声称 TPR@1%FPR。
- 30 个校准负例的 0 FP 单侧 95% CP 上界为 0.0950；校准本身也不支持 1% FPR。
- 10 个测试说话人提供说话人级 cluster 区间；说话人数量仍少，区间应视为不确定性上界而非部署保证。
- P 是 PerTh decoder confidence，不是独立检测器；Parallel 的 OR 行为受 A 通道影响。
- 结果仅适用于 LibriSpeech dev-clean、16 kHz、当前 GN20 实现与固定消息。

---

## 7. 预算与停止条件

- 预计计算：130 条测试片段 ×2 条件；P 主分析约 260 次 decoder 评分；Parallel 对照另加约 100 次水印构造与 200 次评分。实测单条 P 评分约 1.0 s（Clean）/0.4 s（GN20），预计总耗时 <15 min（4 threads，CPU）。
- 不训练、不下载、不改变权重、不写入 A095。
- 停止条件：输入哈希不匹配；校准/测试说话人或 ID 交叉；冻结阈值不能复现；测试记录非有限值；任何阶段尝试用 test 分数拟合阈值。

---

## 8. 预期输出

- `evidence/bench/gn20_confirmation/split_audit.json`
- `evidence/bench/gn20_confirmation/frozen_thresholds.json`
- `evidence/bench/gn20_confirmation/calibration_scores.csv`
- `evidence/bench/gn20_confirmation/test_scores.csv`
- `evidence/bench/gn20_confirmation/metrics.json`
- `evidence/bench/gn20_confirmation/figures/*.png`
- `evidence/bench/gn20_confirmation/cases/*`（CSV + 代表性音频）
- `docs/bench/GN20_CONFIRMATION_REPORT.md`
- 校验和与全局证据索引更新

本设计在任何确认测试评分之前冻结；后续报告必须区分确认结果与 Pilot 结果。