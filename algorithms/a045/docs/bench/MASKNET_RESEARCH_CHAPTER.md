# 独立研究章节：MaskNet(A,P) 的梯度失衡、通道塌缩与修复尝试

- 日期：2026-11-27（UTC）
- 对象：本项目**独立重实现**的 11,090 参数 `MaskNet(A,P)` 路由器；**不是作者官方 MaskNet，未加载作者权重**。
- 前序证据：`evidence/bench/masknet_phase01/`（Phase 1）、`evidence/bench/masknet_phase1b/`（Phase 1b）。
- 冻结协议：[`MASKNET_PHASE01_PROTOCOL.md`](MASKNET_PHASE01_PROTOCOL.md)、[`MASKNET_PHASE1B_PROTOCOL.md`](MASKNET_PHASE1B_PROTOCOL.md)。
- 详细报告：[`MASKNET_PHASE01_REPORT.md`](MASKNET_PHASE01_REPORT.md)、[`MASKNET_PHASE1B_REPORT.md`](MASKNET_PHASE1B_REPORT.md)。
- 正式判定：**`PHASE1B_NEGATIVE_STOP_MASKNET_TRAINING_RESEARCH`**。按训练前冻结的规则停止本轮训练研究；没有事后修改成功标准。

> 本章回答一个问题：在冻结官方 AudioSeal/PerTh 的前提下，为什么只训练一个小型时域路由器会塌缩成 A-only，哪些修复能把 P 通道救回来，以及为什么最终仍判为负结果。

---

## 1. 研究问题与边界

论文的复用公式是

\[
\tilde{x}=x+m_A\odot\delta_A+m_P\odot\delta_P,\qquad (m_A,m_P)\in(0,1)^2
\]

其中 `δ_A`、`δ_P` 是 AudioSeal 与 PerTh 的残差，`m_A`、`m_P` 是逐样本、逐采样点的路由掩码。论文的 `MaskNet(A,P)` 权重与训练配方未公开；公开的历史 `masknet.pt` 是 `MaskNet_AT_P`，掩码接近 1，不能作为论文路由器。

本项目按论文公开描述独立实现：

| 组件 | 实现 |
|---|---|
| 路由器 | 1D-CNN：`Conv1d(1→24,9)→ReLU→Conv1d(24→24,9)→ReLU→Conv1d(24→24,9)→ReLU→Conv1d(24→2,9)→sigmoid`，11,090 参数 |
| 输入 | 波形 `x`（16 kHz，单通道） |
| 输出 | 两通道掩码 `m_A`、`m_P`，最后一层 bias 初始为 0 |
| 冻结 | AudioSeal 生成器/检测器、PerTh 全部冻结；优化器只含路由器参数 |
| 损失 | 论文 Eq. 8 的检测项 + MSE + quiet 项 + reg 项（本项目自设权重） |
| 训练 | 单批 4 条 4 s 片段、20 dB 高斯噪声；验证 4 位说话人 / 40 条 |
| 测试/校准 | **未加载、未使用** |

边界从一开始就写死：单批、4 条训练片段、4 位验证说话人；即使全部通过，也只能说明“单批筛选通过、Phase 2 可行”，不能说明泛化、统计非劣效或论文数值复现。

---

## 2. Phase 0/1：管线成立，但路由器塌缩为 A-only

### 2.1 Phase 0 通过了什么

Phase 0 只验证管线与冻结纪律，不训练：

- 30 对 PerTh 内部/公开分数平均差 `3.64e-5`、最大 `3.36e-4`、Pearson `0.99999998`；librosa 控制为 0；
- A/P 波形梯度范数 231.07 / 12.84；末层通道梯度 1.297 / 0.149，两通道均有梯度；
- 训练前后 AudioSeal/PerTh 权重 SHA-256 完全一致；优化器只含路由器参数。

结论：CPU 上可以真实反传，冻结纪律成立；这不等于路由有效。

### 2.2 Phase 1 的 400 步结果

| 项 | 结果 |
|---|---|
| 步数 / 耗时 | 400/400 步，训练 321.6 s；评测 201.4 s；合计 536.9 s |
| 训练损失 | 6.936 → 3.804 |
| 损失下降归属 | A BCE 贡献 **97.6%**；PerTh 项反而从 0.884 变差到 0.988 |
| 掩码轨迹 | 第 39 步 `m_A > 0.99`；第 48 步 `m_P < 0.01` |
| 最终掩码 | `m_A = 0.99997`、`m_P = 0.000206` |
| 退化标志 | `single_channel_suppressed=true`、`P_all_zero=true` |
| validation clean | A presence 1.0000、bit acc 1.0000、P public 0.0244、SNR 27.71 dB |
| 相对 Parallel | P public 配对下界 **−0.9953**（要求 ≥ −0.02） |
| 等价边界 | 6 项仅 5 项通过；`equivalence_all_pass=false` |
| 判定 | Level 0；Level 1/2/3 未达到 |

这不是“P 通道没有梯度”，而是优化过程把 P 推到 sigmoid 下饱和、把 A 推到上饱和。Phase 1 的结论是负结果，也自然提出三个假设：

- **H1**：Eq. 8 的 reg 项在抑制 P；
- **H2**：AudioSeal 的检测梯度主导共享 trunk 与 P 通道；
- **H3**：P 通道的 sigmoid 饱和使梯度逐步消失。

---

## 3. Phase 1b 的梯度证据

诊断在 4 条固定训练片段、固定 20 dB 噪声种子上做一次不更新参数的前向/反向；数值来自 `stage11_diagnostics/init.json` 与 `final.json`。

### 3.1 H2 成立：AudioSeal 主导共享 trunk 与 P 通道

| 量 | 初始化 | 最终 |
|---|---:|---:|
| 末层 P/A 检测梯度范数比 | 0.0644 | 0.0586 |
| AudioSeal 对共享 trunk 的加权占比 | 83.9% | 94.6% |
| PerTh 对共享 trunk 的加权占比 | 5.6% | 0.26% |
| AudioSeal 对 `m_P` 的梯度范数 | 1.631 | 2.043 |
| PerTh 对 `m_P` 的梯度范数 | 0.0920 | 0.00676 |
| A 检测 / P 检测 对 `m_P` 的倍数 | 17.7× | 302× |

初始时 PerTh 对 `m_P` 的梯度并不是 0；但 AudioSeal 对同一个 `m_P` 的梯度是它的 17.7 倍，对共享 trunk 的梯度也远大于 PerTh。最终倍数扩大到 302 倍。**P 通道不是“断流”，而是在共享特征与 P 通道上都被 A 检测项压过。**

### 3.2 H3 成立：sigmoid 饱和使梯度逐步消失

`control_300` 的逐步日志：

| 窗口 | 末层 P 梯度均值 | 末层 A 梯度均值 |
|---|---:|---:|
| 第 0–20 步 | 0.4728 | 4.1367 |
| 第 40–60 步 | 0.0207（4.4%） | 0.0114（0.28%） |
| 最后 20 步 | 0.00509（1.1%） | 0.00138（0.03%） |

P 掩码 std 从 0.00129（初）降到 0.00053（第 50 步）、0.00019（末）；A 均值到末步为 0.99998。A 梯度在 40–60 步已下降约 362 倍，末段约 2,992 倍。**这是整体饱和，不是 P 通道单独断流。**

### 3.3 H1 不成立：reg 不是主因

| 量 | 初始化 | 最终 |
|---|---:|---:|
| reg 对 `m_P` 的梯度范数 | 1.977e−4 | 1.977e−4 |
| reg 在 `m_P` 各损失梯度中的占比 | **0.0115%** | 0.0096% |
| reg vs PerTh 检测，`m_P` 梯度余弦 | −0.0136 | −0.0076 |
| reg vs PerTh，`m_P` 符号冲突率 | 51.6% | 49.5% |

reg 对 P 的绝对梯度大于对 A，但量级只有 PerTh 检测项的约 0.2%，方向余弦接近 0，符号冲突率接近随机。把塌缩归因于 reg 系数 0.1 不成立。

### 3.4 机制归纳

1. 初期：A 检测损失在 `m_A` 上给出最大下降方向，同时对 `m_P` 产生强交叉梯度；共享 trunk 的 A 梯度约为 P 的 12.3 倍。
2. 中期：`m_A` 先冲高并进入 sigmoid 饱和；P 的自身检测梯度小于 A 的交叉梯度，无法维持 P。
3. 后期：两通道都进入低梯度区；P 被压到 0.0002，A 到 0.99997。末层权重行并未单独饱和（偏置仅 0.024 / −0.030），塌缩由 trunk 特征与两行权重共同实现。

---

## 4. 固定系数扫描：clean 可行点仍是常数掩码

为了判断“是否根本不存在双通道可行区”，Phase 1b 在训练前预注册了 81 点固定系数扫描：

\[
\tilde{x}=x+\alpha\,\delta_A+\beta\,\delta_P,\qquad
\alpha,\beta\in\{0,0.125,\ldots,1\}
\]

- 数据：4 条训练片段，clean 与 GN20 两种条件；
- 可行性：A presence ≥ Parallel − 0.02、P public ≥ Parallel − 0.02、bit acc ≥ 0.995、SNR ≥ Parallel + 1.0 dB；
- 选点：最大 SNR → 最大最小余量 → 最接近 `(0.75,0.75)`。

结果：

| 项 | 结果 |
|---|---|
| 扫描规模 / 耗时 | 81 点 × 4 条 × 2 条件，47.889 s |
| clean 可行点 | **3 个**：`(0.75,0.875)`、`(0.875,0.875)`、`(1.0,0.875)` |
| 选中点 | **`(0.75,0.875)`** |
| 选中点 clean | A 0.9850、P 0.9995、SNR 16.65 dB |
| 验证 40 条 clean | A 0.9925、bit 1.0、P 0.9992、SNR 16.228、PESQ 4.262、STOI 0.9941 |
| clean 相关性 | SNR vs P public **−0.928**；SNR vs A presence −0.108 |
| GN20 | A 0.3703、P 0.6482、bit 0.8547；**低于 Parallel** 0.5233 / 0.7466 / 0.9578 |

关键解读：

- 双通道检测与 SNR 在 clean 上**确实可以共存**，所以 Phase 1 的塌缩不是“数据中不存在可行解”；
- 但选中的是**全局常数掩码**，不是内容相关的自适应路由；它只能证明可行性边界，不能证明 MaskNet 学到了路由；
- 该点在 GN20 下明显低于 Parallel，说明 clean 上的固定折中不能迁移到噪声条件；
- SNR 与 P public 强负相关（−0.928），而 SNR 与 A presence 几乎不相关（−0.108）：提高 P 的能量是 SNR 代价的主要来源。

---

## 5. 五种修复变体

所有变体均为 300/300 步、有限损失/梯度、无 NaN/零梯度停止；优化器仅路由器。训练时间 240.6–247.7 s，完整变体（训练+评测）281–288 s。

| 变体 | 设计 | 验证 A 均值 | 验证 P 均值 | clean A pres | clean P pub | clean SNR | 失败项 |
|---|---|---:|---:|---:|---:|---:|---|
| `control_300` | 论文公式重实现，300 步对照 | 0.99998 | 0.00010 | 0.99998 | 0.0243 | 27.71 | S2,S3,S4,S6 |
| **`det_norm`** | L_A/L_P 除以冻结预训练常数 5.4533 / 0.8838 | **0.94974** | **0.82879** | **0.99795** | **0.99194** | **17.41** | **S3 only** |
| `balance_p8` | λP=8 | 0.99991 | 1.00000 | 0.99928 | 0.99998 | 14.99 | S2,S3,S4 |
| `init_lr` | 末层权重 ×0.25、bias=logit(0.75/0.875)、lr 5e−4→5e−5 | 0.99959 | 0.01352 | 0.99998 | 0.0288 | 27.71 | S2,S3,S4,S6 |
| `min_floor` | 0.10 通道均值下限惩罚（独立改进，非论文公式） | 0.99970 | 0.06120 | 0.99998 | 0.0513 | 27.35 | S3,S4,S6 |

### 5.1 `det_norm`：唯一接近通过

`det_norm` 是自设的检测损失归一化技巧，不属于论文公式：把 A/P 两个检测损失分别除以冻结预训练阶段观测到的常数 `5.4533` 与 `0.8838`，使两项在优化中的量级可比。

**改善部分**：

- P 通道被救回：验证 P 均值从 `0.00010`（control）提升到 `0.82879`，clean P public 从 `0.0243` 提升到 `0.99194`；
- 双通道检测共存：A presence 0.99795、bit acc 1.0、P public 0.99194；
- 质量可接受：SNR 17.408 dB、PESQ 4.210、STOI 0.99363；
- S4 六项说话人聚类 2.5% 下界**全部通过**：

| 指标 | 配对均值差 | speaker-cluster 下界 | 门槛 | 判定 |
|---|---:|---:|---:|---|
| A presence | −0.00133 | −0.00288 | ≥ −0.02 | PASS |
| P public | −0.00804 | **−0.01530** | ≥ −0.02 | PASS |
| A bit acc | 0.00000 | 0.00000 | ≥ −0.005 | PASS |
| SNR | +2.41898 | +2.18822 | ≥ +1.0 dB | PASS |
| PESQ-WB | +0.03057 | +0.02415 | ≥ −0.1 | PASS |
| STOI | +0.00163 | +0.00110 | ≥ −0.01 | PASS |

- S5：末层 A/P 梯度 0.4245 / 0.3951，均远大于 1e−8；
- S6：候选 P public − A_only P public = **0.96765**（要求 ≥ 0.5）；固定扫描 P_only 0.9990 > A_only 0.0111；
- 逐片段：SNR 增益 40/40 为正，最小 +1.12 dB、最大 +4.78 dB；P public 最小 −0.0749（12/40 为负）；PESQ 最小 −0.1386（4/40 为负，但聚类下界仍为正）。

**未通过原因（唯一失败项 S3）**：

- 预注册 S3 要求验证 clean 上两通道均值都在 `[0.10, 0.90]`，且两通道 std > 1e−3；
- `det_norm` 的 A 均值 **0.94974 > 0.90**；P 均值 0.82879 在区间内；A/P std 为 0.0482 / 0.1566，均远大于 1e−3；
- 没有 `A_all_one`、`P_all_zero`、`single_channel_suppressed` 标志；A 并非严格全 1，但 p50 约 0.97，绝大多数时频点仍接近全开；
- 因此按协议，**只能写成“部分改善/仅差 S3”，不能写成通过**。没有放宽 0.90 上界，也没有用 S4 的通过覆盖 S3 的失败。

**为什么不能再往前一步**：

- A 饱和来自 A 检测项在 `m_A` 上的主导梯度与共享 trunk 的 A 偏置；`det_norm` 只平衡了两项损失的量级，没有改变“A 检测是主要下降方向”这一结构；
- 在 4 条训练片段上继续加正则/降学习率只能改变塌缩速度，`init_lr` 已证明会延迟但不会避免 A-only；
- 继续调 loss 权重或阈值会越过预注册边界，属于事后调参，本轮明确不做。

### 5.2 `control_300` 与 `init_lr`：A-only 吸引子

- `control_300`：第 35 步 A > 0.99、第 41 步 P < 0.01；最终 A 0.99998 / P 0.00010；P public 下界 −0.9953。
- `init_lr`：从可行区 `(0.75,0.875)` 初始化，前 60 步 A/P 都在 0.79 左右，第 75 步 A 0.915、P 0.694，第 129 步 A > 0.99，第 200 步 P 0.029，末步 P 0.0135。**降低学习率与较好初始化只延迟塌缩，没有改变吸引子。**

### 5.3 `balance_p8`：全开吸引子

`λP=8` 让 P 快速升到 1.0，A 也升到 0.9999；最终掩码几乎恒为 1，等于 Parallel。clean 六项与 Parallel 几乎逐位相同，SNR 增益 +0.0001 dB，S4 失败。这不是“P 被抑制”，而是“路由消失”。

### 5.4 `min_floor`：独立改进未达目标

0.10 均值下限惩罚把 P 从 0.0001 抬到 0.0612，仍未达到 0.10；A 仍为 0.9997；P public 0.0513，S4/S6 失败。该变体明确不属于论文公式，不能作为论文机制证据。

---

## 6. 冻结门槛与正式判定

训练前冻结的 S1–S6（未修改）：

- **S1**：300/300 步完成，损失与梯度有限；
- **S2**：训练与验证掩码均无全 0/全 1/单通道抑制/通道相同；
- **S3**：验证 clean 两通道均值均在 `[0.10, 0.90]`，两通道 std > 1e−3；
- **S4**：相对 Parallel 的六项非劣效下界全部通过（A presence ≥ −0.02；P public ≥ −0.02；bit ≥ −0.005；SNR ≥ +1.0 dB；PESQ ≥ −0.1；STOI ≥ −0.01；4 位验证说话人 speaker-cluster 2.5% 下界）；
- **S5**：最终步末层 A、P 梯度范数均 > 1e−8；
- **S6**：候选 P public − A_only P public ≥ 0.5，且固定扫描 P_only > A_only。

| 变体 | S1 | S2 | S3 | S4 | S5 | S6 | 通过 |
|---|---|---|---|---|---|---|---|
| `control_300` | pass | fail | fail | fail | pass | fail | no |
| `det_norm` | pass | pass | **fail** | pass | pass | pass | no |
| `balance_p8` | pass | fail | fail | fail | pass | pass | no |
| `init_lr` | pass | fail | fail | fail | pass | fail | no |
| `min_floor` | pass | pass | fail | fail | pass | fail | no |

判定规则：任一变体 S1–S6 全过 → 单批筛选通过、报告 Phase 2 可行性并等待批准；全部失败 → 停止 MaskNet 训练研究、整理负结果。

本轮没有任何变体全过，因此：

**`PHASE1B_NEGATIVE_STOP` / `PHASE1B_NEGATIVE_STOP_MASKNET_TRAINING_RESEARCH`**

必须同时写清：

1. **不是“P 通道完全不可救”**：`det_norm` 把 P public 从 0.024 提升到 0.992，六项检测/音质边距全部通过；
2. **也不是“A 饱和已解决”**：A 均值 0.9497 > 0.90，按协议不能称为满足单批筛选条件；
3. **没有事后修改成功标准**：S3 的 0.90 上界、S4 的六项下界、S6 的 0.5 差值均在训练前冻结；报告只记录“仅差 S3”，没有写成通过。

---

## 7. 公平对照与 GN20

Phase 1b 在同一验证集上给出不依赖学习路由的对照：

| 方法（validation clean，40 条） | A presence | P public | SNR dB |
|---|---:|---:|---:|
| `det_norm` | 0.99795 | 0.99194 | 17.41 |
| `Parallel_A_P` | 0.99928 | 0.99998 | 14.99 |
| 扫描选点 `(0.75,0.875)` | 0.9925 | 0.9992 | 16.228 |
| `A_only` | 0.99998 | 0.0243 | 27.71 |
| `P_only` | — | 0.9990 | — |
| 固定静音门控 | 报告 §6 | 报告 §6 | 报告 §6 |

`det_norm` 的意义是“双通道检测 + SNR 可以共存”，不是“优于 Parallel”：它的 A presence 仍比 Parallel 低约 0.0013，P public 低约 0.0080，SNR 高 2.42 dB；S4 只要求非劣效下界不低于 −0.02，并没有要求超过 Parallel。

GN20（描述性，不参与 S4）：

| 方法 | A presence | P public | bit acc |
|---|---:|---:|---:|
| `det_norm` | 0.5065 | 0.5803 | — |
| `Parallel_A_P` | 0.5233 | 0.7466 | 0.9578 |
| 扫描选点 `(0.75,0.875)` | 0.3703 | 0.6482 | 0.8547 |

在 GN20 下，`det_norm` 的 P 仍低于 Parallel；这说明 clean 上的改进不能直接外推到噪声条件。GN20 未参与 S4，不构成额外通过/失败门槛。

---

## 8. Phase 2 数据条件

Phase 2 未启动，原因不是代码，而是数据：

| 项 | 本项目 | 论文（train-clean-100） |
|---|---|---|
| 训练说话人 | 20 | 约 251 |
| 训练片段 | 200 | 约 28,500 |
| 训练音频 | **0.5416 h** | 约 100 h |
| 验证 | 4 位 / 40 条 | 未公开 |
| calibration | 6 位 / 60 条（未用于 Phase 1b） | 未公开 |
| 测试 | 10 位封存（30 正 + 100 负） | 未公开 |

四向说话人、话语 ID、源音频 SHA-256 均不相交；未下载数据、未复用 calibration/test。按论文规模，当前训练音频差约两个数量级，Phase 2 的数据条件不具备。

---

## 9. 研究结论与不可声称

**结论**：

1. 在冻结官方 A/P 的条件下，A 检测梯度主导共享 trunk 与 P 通道（H2），P 通道随后进入 sigmoid 饱和（H3）；reg 不是主因（H1 不成立）。
2. 双通道检测在 clean 上存在可行区，但固定系数选点是常数掩码，不是自适应路由；GN20 下低于 Parallel。
3. `det_norm` 能把 P 通道从“被压死”救到“可用”，S4/S5/S6 全过；但 A 均值 0.94974 超过预注册 S3 的 0.90 上限，因此**未通过单批筛选**。
4. 其余四个变体分别落入 A-only、全开或 P 不足；降低学习率只延迟塌缩。
5. 按训练前冻结的规则，本轮 MaskNet 训练研究停止；没有启动 Phase 2/3。

**不可声称**：

- 不得称为作者官方 `MaskNet(A,P)`，或声称加载了作者路由器权重；
- 不得称为“自适应路由有效”“论文 MaskNet 已复现”或“论文数值复现”；
- 不得把 `det_norm` 的“仅差 S3”写成通过，或事后放宽 S3/S4；
- 不得把固定扫描点 `(0.75,0.875)` 当作学习路由或论文结果；
- 不得把 `min_floor` 当作论文公式的一部分；
- 不得把单批 4 条训练片段 / 4 位验证说话人的结果外推为泛化、统计非劣效或 TPR/FPR 结论；
- 负结果不由论文路由器设计证伪，只说明本项目在当前数据、损失权重与初始化下的独立重实现未通过预注册筛选。

---

## 10. 证据与复现

| 内容 | 路径 |
|---|---|
| Phase 0/1 协议 | `docs/bench/MASKNET_PHASE01_PROTOCOL.md` |
| Phase 0/1 报告 | `docs/bench/MASKNET_PHASE01_REPORT.md` |
| Phase 0/1 证据 | `evidence/bench/masknet_phase01/` |
| Phase 1b 协议 | `docs/bench/MASKNET_PHASE1B_PROTOCOL.md` |
| Phase 1b 报告 | `docs/bench/MASKNET_PHASE1B_REPORT.md` |
| Phase 1b 证据 | `evidence/bench/masknet_phase1b/` |
| 阶段 11 封存包 | `evidence/bench/masknet_phase1b/archive/phase01_evidence.tar.gz` |
| 最终封存清单 | `evidence/bench/masknet_final_seal/` |

```bash
cd algorithms/a045

# Phase 0/1（重跑会写入新目录，不覆盖历史证据）
./.venv/bin/python scripts/bench/train_masknet_phase01.py \
  --outdir evidence/bench/masknet_phase01_rerun
./.venv/bin/python scripts/bench/analyze_masknet_phase01.py \
  --rundir evidence/bench/masknet_phase01_rerun

# Phase 1b
./.venv/bin/python scripts/bench/run_masknet_phase1b.py \
  --outdir evidence/bench/masknet_phase1b_rerun
./.venv/bin/python scripts/bench/analyze_masknet_phase1b.py \
  --rundir evidence/bench/masknet_phase1b_rerun

# 校验历史证据（只读）
cd evidence/bench/masknet_phase01 && sha256sum -c checksums.sha256
cd ../masknet_phase1b && sha256sum -c checksums.sha256
cd .. && sha256sum -c ../masknet_phase1b/archive/phase01_files.sha256
```

上述重跑命令故意写到 `_rerun` 目录；不要覆盖 `masknet_phase01/` 与 `masknet_phase1b/` 的历史结果。