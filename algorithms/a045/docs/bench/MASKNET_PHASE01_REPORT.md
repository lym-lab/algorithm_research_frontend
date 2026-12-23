# A045 MaskNet(A,P) Phase 0/1 报告

- 日期：2026-11-27（UTC）
- 对象：本项目**独立重实现**的轻量 MaskNet(A,P) 路由器
- 协议：[`MASKNET_PHASE01_PROTOCOL.md`](MASKNET_PHASE01_PROTOCOL.md)（v1.1，训练前冻结）
- 证据：[`evidence/bench/masknet_phase01/`](../../evidence/bench/masknet_phase01/README.md)
- 身份声明：**不是作者官方 MaskNet；未加载、未冒充作者权重；不声称论文数值复现。**

---

## 1. 结论摘要

| 问题 | 结论 |
|---|---|
| Phase 0 工程门 | **PASS**：30 对 PerTh 一致性、双通道梯度、冻结哈希、优化器审计全部通过 |
| Phase 1 是否跑完 | **是**：400/400 步，321.6 s；总运行 536.9 s，低于 3,300 s 上限 |
| 是否出现训练退化 | **是**：`m_P` 被压到 ≈0、`m_A` 饱和到 ≈1；`Learned_final` 与 `A_only` 数值上几乎相同 |
| 预登记等价检查 | **未全部通过**（6 项中 5 项通过；P public confidence 下界 −0.9953，要求 ≥−0.02） |
| 结果分级 | **Level 0（管线可用）**；Level 1 未达到，Level 2/3/4 未达到 |
| 是否具备正式训练条件 | **工程条件具备；科学条件不具备**（见 §10） |
| 是否启动 Phase 2/3 | **否**；本轮未启动，后续需另行批准 |
| 测试集 / calibration | 未加载、未训练、未调参、未用于阈值 |
| 官方权重 | 未修改；训练前后 SHA-256 完全一致 |

一句话结论：**Phase 0/1 管线真实跑通，但在当前自设损失权重与单批设置下，路由器塌缩为“全 A、无 P”的固定路由，不能称为自适应路由，也不能作为扩大训练的依据。**

---

## 2. 身份与边界

### 2.1 本实现是什么

- 路由器：1D-CNN，`Conv1d(1→24,k=9)` 四层 + ReLU + 末层 2 通道 + sigmoid，11,090 参数；随机初始化 seed=123，末层 bias 置零。
- 训练对象：仅路由器；官方 AudioSeal generator/detector 与 PerTh `perth_net` 全部 `requires_grad_(False)` 并冻结。
- 损失：论文 Eq.6–9 的四个项；损失权重 `λ_A=1, λ_P=1, λ_w=20, λ_q=2, λ_r=1` 为本项目自设（论文未公开 λ）。
- 数据：LibriSpeech dev-clean 的 300 条校准负样本，按哈希排序切分为 20/4/6 位说话人（200/40/60 条）；Phase 1 只用 4 条固定训练片段，验证用 4 位未参与训练的说话人共 40 条。
- 测试：10 位既有测试说话人、30 条正例 + 100 条负例保持封存；本报告未使用。

### 2.2 本实现不是什么

- 不是作者官方 MaskNet，也没有作者权重/训练代码可加载。
- 不是论文的 train-clean 全量训练，不是论文 14 条件 / TPR@1%FPR 复现。
- 不是“训练收敛”的模型；只是 4 条固定片段、400 步的单批过拟合 pilot。
- 本报告不计算任何阈值、TPR 或 FPR。

详细的自设参数、容差和数据规则见协议 v1.1；本报告只报告执行结果。

---

## 3. 执行记录

| 项 | 值 |
|---|---|
| 命令 | `.venv/bin/python scripts/bench/train_masknet_phase01.py --outdir evidence/bench/masknet_phase01` |
| 开始/结束 | 2026-11-27 20:21–20:30（本地时间） |
| Phase 0 | 30 对一致性 + 冻结/梯度检查，PASS |
| 训练 | 400 步；321.574 s；预算 2,700 s；未触发停止规则 |
| 评测 | 201.421 s；968 条记录（44 片段 × 11 候选 × 2 条件） |
| 总耗时 | 536.886 s（8.95 min）；上限 3,300 s；`wall_clock_under_cap=true` |
| 峰值 RSS | 2,408.9 MB |
| 最终状态 | `PHASE1_COMPLETED` |
| checkpoint | init、step 100/200/300、final；含优化器状态（init 除外） |
| 数据隔离 | `test_used=false`、`test_loaded=false`、`calibration_used=false` |
| 权重完整性 | `frozen_unchanged=true`、`official_weights_modified=false`、`authors_masknet_used=false` |

运行前后关键哈希：

| 对象 | SHA-256 |
|---|---|
| 路由器 init | `607c3e8c7f0c357e2f4003d8cca71121d8b4fe7cc8e65ef47358739c1045cc1e` |
| 路由器 final | `e2540e4602a2b692745696b4b861977aa4f2b3ef164022f25fa0d41e10bd0875` |
| AudioSeal generator | `7adc6af8509b728b128d232b898a126d7e1ff1d21ac8f635d54216fadb04ac5d` |
| AudioSeal detector | `6feb06df4da73af098ca2cc71118e9adb78a0a0f82479b44ac00ada793718d5e` |
| PerTh net | `f09a27eb40a83797218fbe37418d9803e39c55f575acf552552daf062d90be57` |

优化器审计：优化器参数集合恰好等于路由器 8 个参数张量 / 11,090 个标量，与冻结参数集合交集为空。历史 `weights/masknet.pt` 只在 Phase 0 读取元数据（16,866 参数、不同 state 摘要），未载入、未用于训练。

---

## 4. Phase 0：冻结、梯度与一致性

### 4.1 PerTh 三路一致性（30 对）

6 条片段 × 5 种波形（clean、Parallel、router_init、Parallel+GN20、router_init+GN20），比较口径均为 `clip(0,1)` 后的均值：

| 量 | 实测 | 预登记容差 | 判定 |
|---|---:|---:|---|
| torchaudio 内部路径 vs 公开路径，平均绝对差 | 3.639e−5 | ≤0.002 | PASS |
| torchaudio 内部路径 vs 公开路径，最大绝对差 | 3.361e−4 | ≤0.01 | PASS |
| 同上，Pearson r | 0.999999981 | ≥0.999 | PASS |
| librosa 控制路径 vs 公开路径，最大绝对差 | 0.0 | ≤1e−5 | PASS |

结论：公开评分接口与内部 decoder 路径的差异只来自重采样器（torchaudio vs librosa polyphase）；decoder/接口本身在控制路径上逐位一致。评测中逐条记录的 `P_internal_minus_public` 最大绝对值为 `5.05e−4`，仍远低于 0.01 容差。

### 4.2 梯度与冻结

| 检查 | 结果 |
|---|---|
| `∂L_A/∂y` 范数 | 231.072 |
| `∂L_P/∂y` 范数 | 12.836 |
| 末层 A 通道梯度范数 | 1.2969 |
| 末层 P 通道梯度范数 | 0.1490 |
| 路由器全部参数梯度有限 | 是 |
| 两通道末层梯度均 >1e−8 | 是 |
| 冻结参数 `requires_grad=False` | 是 |
| 训练前后冻结 state SHA-256 | 完全一致 |

重要含义：**在初始化点，P 通道的梯度路径是通的，P 通道梯度非零。**因此后文的 P 塌缩不能归因于“PerTh 路径没有梯度”或“接口接错”。

---

## 5. Phase 1 训练

### 5.1 损失轨迹（单批 4 条，400 步）

| 量 | 第 0 步 | 第 399 步 | 最后 20 步均值 |
|---|---:|---:|---:|
| 总损失 | 6.9362 | 3.8040 | 3.9196 |
| AudioSeal BCE | 5.4533 | 2.3963 | 2.5044 |
| PerTh `1−c` | 0.8838 | 0.9877 | 0.9952 |
| 波形 MSE（归一化） | 0.007655 | 0.001515 | 0.001515 |
| quiet loss | 0.19714 | 0.19434 | 0.19434 |
| reg loss | 0.051737 | 0.001021 | 0.001021 |

总损失下降 3.1322，但这不是四项均衡改善。按 Eq.6 权重拆分：

- AudioSeal BCE 变化 −3.0570（权重 1）
- PerTh 项变化 **+0.1040**（权重 1，**变差**）
- 波形 MSE 变化 −0.006139 × 20 = −0.1228
- quiet 变化 −0.002807 × 2 = −0.0056
- reg 变化 −0.05072 × 1 = −0.0507

加权合计 −3.1322，其中 AudioSeal BCE 贡献约 **97.6%** 的下降；PerTh 项反而上升约 0.104。也就是说，优化器选择的是“牺牲 P、改善 A”的方向，而不是同时改善两个通道。

### 5.2 掩码塌缩

| 量 | 第 0 步 | 第 399 步 | 最后 20 步 |
|---|---:|---:|---:|
| `m_A` 均值 | 0.5023 | 0.99997 | 0.99997 |
| `m_P` 均值 | 0.5123 | 0.000206 | 0.000206 |
| `m_A` std | 9.971e−4 | 1.156e−4 | 1.156e−4 |
| `m_P` std | 1.289e−3 | 2.522e−4 | 2.522e−4 |
| `m_A` 范围（最后 20 步均值） | — | [0.9766, 1.0] | — |
| `m_P` 范围（最后 20 步均值） | — | [2.7e−8, 0.0428] | — |
| A/P 掩码相关 | −0.6726 | −0.9311 | −0.9309 |

塌缩时间点（训练集）：

- 第 38 步：`m_P` 均值首次 <0.1；
- 第 39 步：`m_A` 均值首次 >0.99；
- 第 48 步：`m_P` 均值首次 <0.01；
- 之后 350 步基本保持饱和，没有恢复。

![训练掩码与 SNR](../../evidence/bench/masknet_phase01/figures/train_masks.png)

### 5.3 训练期检测分数（20 dB 高斯噪声）

| 量 | 第 0 步 | 第 399 步 | 最后 20 步均值 |
|---|---:|---:|---:|
| A presence | 0.0628 | 0.5392 | 0.5209 |
| A bit accuracy | 0.5781 | 0.9375 | 0.9570 |
| P raw confidence | 0.1162 | 0.0123 | 0.00468 |
| 波形 SNR | 21.16 dB | 28.20 dB | 28.20 dB |
| 裁剪前越界比例 | 0 | 0 | 0 |
| 总梯度范数 | 2.981 | 0.0447 | 0.00873 |

A presence 在约 0.52 附近平台化，已经接近该检测器在 GN20 下对全 A 残差的响应；P confidence 则跌到噪声水平。没有 NaN/Inf，没有零梯度停止，没有预算截断。

![训练损失](../../evidence/bench/masknet_phase01/figures/train_losses.png)

![训练梯度](../../evidence/bench/masknet_phase01/figures/train_gradients.png)

---

## 6. 评测与基线

### 6.1 评测规模

44 条片段（train 4 + validation 40）× 11 候选 × 2 条件（clean、GN20）= **968 条记录**。所有候选共享同一条片段/条件的 GN20 噪声；PESQ/STOI 只在 clean 条件计算。无失败、无重复、无非有限指标；`clip_fraction_after` 全为 0，`clip_fraction_pre` 最大也为 0。

11 个候选：clean、Zero、A_only、P_only、Parallel_A_P、Fixed_0.5_0.5、Fixed_0.75_0.25、Fixed_0.25_0.75、Fixed_silence_gate、Learned_init、Learned_final。

### 6.2 validation clean（40 条 / 4 位说话人，均值）

| 候选 | A presence | A bit acc | P public | SNR dB | PESQ-WB | STOI |
|---|---:|---:|---:|---:|---:|---:|
| clean | 0.0061 | 0.3906 | 0.0270 | — | — | — |
| Zero | 0.0061 | 0.3906 | 0.0270 | — | — | — |
| A_only | 0.99998 | 1.0000 | 0.0243 | 27.71 | 4.4241 | 0.99848 |
| P_only | 0.00365 | 0.4031 | 1.0000 | 15.28 | 4.2669 | 0.99347 |
| Parallel_A_P | 0.99928 | 1.0000 | 0.99998 | 14.99 | 4.1794 | 0.99200 |
| Fixed_0.5_0.5 | 0.75583 | 0.9844 | 0.8176 | 21.01 | 4.4107 | 0.99790 |
| Fixed_0.75_0.25 | 0.99675 | 1.0000 | 0.2788 | 25.27 | 4.4074 | 0.99858 |
| Fixed_0.25_0.75 | 0.01454 | 0.5922 | 0.9907 | 17.75 | 4.3530 | 0.99620 |
| Fixed_silence_gate | 0.71612 | 1.0000 | 0.9023 | 15.01 | 4.2397 | 0.99220 |
| Learned_init | 0.76052 | 0.9859 | 0.8366 | 20.80 | 4.4073 | 0.99781 |
| **Learned_final** | **0.99998** | **1.0000** | **0.0244** | **27.71** | **4.4241** | **0.99848** |

`Learned_final` 与 `A_only` 的所有列几乎逐位相同；`m_P` 只剩 2.4e−4 量级的残差，P public confidence 仅 0.024。

### 6.3 validation GN20（均值）

| 候选 | A presence | A bit acc | P public |
|---|---:|---:|---:|
| A_only | 0.5228 | 0.9703 | 0.0172 |
| P_only | 0.00383 | 0.3688 | 0.7484 |
| Parallel_A_P | 0.5233 | 0.9578 | 0.7466 |
| Fixed_0.5_0.5 | 0.0867 | 0.6094 | 0.2284 |
| Fixed_0.75_0.25 | 0.3998 | 0.8812 | 0.0651 |
| Fixed_silence_gate | 0.4150 | 0.9422 | 0.6310 |
| Learned_init | 0.0888 | 0.6172 | 0.2409 |
| **Learned_final** | **0.5227** | **0.9703** | **0.0172** |

GN20 下 `Learned_final` 与 `A_only` 仍几乎相同；P confidence 从 Parallel 的 0.7466 掉到 0.0172。

![validation clean 基线](../../evidence/bench/masknet_phase01/figures/baselines_validation_clean.png)

---

## 7. 预登记等价检查（主比较：Learned_final − Parallel，validation clean）

| 指标 | 观察下界（speaker-cluster 2.5%） | 预登记要求 | 判定 |
|---|---:|---:|---|
| AudioSeal presence | +0.000151 | ≥ −0.02 | **PASS** |
| PerTh public confidence | **−0.995280** | ≥ −0.02 | **FAIL** |
| AudioSeal bit accuracy | 0.000000 | ≥ −0.005 | **PASS** |
| 波形 SNR 增益 | +10.1128 dB | ≥ +1.0 dB | **PASS** |
| PESQ-WB | +0.14296 | ≥ −0.1 | **PASS** |
| STOI | +0.00558 | ≥ −0.01 | **PASS** |

六项并非全部通过，`equivalence_all_pass=false`。P confidence 的配对差均值为 −0.9756（paired bootstrap 95% CI [−0.9906, −0.9568]），4 位验证说话人的 P 差分别为 −0.9707、−0.9412、−0.9920、−0.9985；**没有任何一位说话人接近 −0.02 的边界**。这不是“差异不显著”，而是一个很大的、方向一致的下降。

![配对差](../../evidence/bench/masknet_phase01/figures/paired_validation_deltas.png)

需要特别指出：SNR 的 +12.72 dB 和 PESQ/STOI 的提升，主要来自**丢掉了 PerTh 残差**，不是来自对内容的自适应静音门控。`Learned_final` 的掩码接近常数（A≈1、P≈0），所以它实质上是一个“全局 A-only”固定路由。固定 `0.75/0.25` 也能在保留 P=0.279 的同时得到 25.27 dB SNR，说明存在更平滑的固定折中点；学习路由器没有找到它，而是走到了 A-only 的角点。

---

## 8. 退化诊断

`eval_summary.json` 的自动判定（validation，40 条）：

| 标志 | Learned_init | Learned_final |
|---|---|---|
| `A_all_zero` | false | false |
| `A_all_one` | false | **true** |
| `P_all_zero` | false | **true** |
| `P_all_one` | false | false |
| `A_constant` | false | false（std 1.16e−4，略高于 1e−4 阈值） |
| `P_constant` | false | false |
| `single_channel_suppressed` | false | **true** |
| `channels_identical` | false | false（相关 −0.933） |
| `degenerate` | false | **true** |

严格按协议定义：

- `m_P` 的 99.99% 采样点 <0.01，`P_all_zero=true`；
- `m_A` 的 99.997% 采样点 >0.99，`A_all_one=true`；
- `single_channel_suppressed=true`；
- 两个通道并未完全相同（A 高/P 低，相关系数 −0.933），但这不是“两通道协同”，而是“A 开、P 关”的固定分工。

### 8.1 为什么会出现塌缩

已确认的事实：

1. Phase 0 在初始化点测得 P 通道末层梯度 0.1490、P 对波形梯度 12.836，均非零；因此不是梯度断开。
2. 训练总损失下降主要来自 AudioSeal BCE（−3.057 / 总 −3.132），PerTh 项反而变差（+0.104）。
3. `m_P` 在约 48 步内被压到 <0.01，之后不再恢复；`m_A` 在约 39 步内饱和到 >0.99。
4. 自设损失中 reg 对 P 的系数是 0.1、对 A 是 0.001；λ 均为本项目自设，论文未公开。P 通道的检测收益不足以抵消其正则/质量代价时，优化器会把它关掉。

可以合理表述为：**在该自设损失权重、单批 4 条片段、400 步的设置下，优化轨迹选择了一个 A-only 的局部角点；这与“P 梯度路径损坏”无关，也不能外推为论文路由器必然如此。** 本实现**没有**做事后因果消融（例如单独去掉 reg、改 λ 重训），因为协议要求训练后不得为改善结果而改口径；相关归因保持为“与观察一致的机制假设”，不是已证明的因果结论。

---

## 9. 结果分级

- **Level 0（管线可用）：达到。** Phase 0 全过；无 NaN；冻结未变；checkpoint/日志/校验和齐全；400 步与评测均在预算内。
- **Level 1（单批拟合）：未达到。** 训练损失下降，但训练集掩码发生单通道塌缩；协议明确要求“训练集掩码未退化”才算 Level 1。
- **Level 2（验证非劣）：未达到。** P public confidence 下界 −0.9953，远低于 −0.02；不是六项全过。
- **Level 3（质量增益）：未达到。** 前置 Level 2 未满足；SNR/PESQ/STOI 的提升是丢弃 P 的副作用，不是自适应路由的增益。
- **Level 4（论文级）：不在本阶段。** 未使用论文规模数据、作者权重、独立校准、TPR@1%FPR 或 14 条件。

因此，本报告只能写“Phase 0/1 管线可用、单批训练发生退化”，**不能写“自适应路由有效”“训练收敛”“复现论文 MaskNet”**。

---

## 10. 是否具备正式训练条件

需要区分两类条件：

### 10.1 工程条件：具备

- CPU 训练/评测可重复，400 步 + 968 条评测共 536.9 s，远低于 1 h；
- 固定数据切分、固定 batch、固定 seed、完整日志、checkpoint、校验和；
- 官方 A/P/PerTh 权重冻结且训练前后哈希一致；
- 优化器只含路由器参数，无冻结参数泄漏；
- 测试集封存、calibration 未使用、无官方权重修改、无作者权重加载；
- Phase 0 一致性/梯度门可自动复现。

### 10.2 科学条件：不具备

- 唯一的学习路由结果塌缩为 A-only，P 通道被关闭；没有出现可用的双通道路由。
- 预登记的 6 个非劣/增益边界只过了 5 个，关键的 PerTh public confidence 失败。
- 训练目标本身允许“牺牲 P 换 A”并把它当成总损失下降；在解决损失平衡和退化问题之前，扩大训练只会放大同一问题。
- 单批 4 条、400 步的结果不能证明泛化，也不能证明论文的自适应路由机制无效；它只证明**本项目的 Phase 1 配置不足以产生非退化路由器**。

**结论：不建议启动 Phase 2/3。** 若用户批准后续工作，应先做一个小规模、预注册的 Phase 1b（例如重新平衡 P 的检测项与 reg 项、或对掩码退化加约束），在同一 4 说话人验证集上确认不再出现 `P_all_zero`/`single_channel_suppressed`，再讨论扩大；不得用本次结果反推论文结论，也不得在测试集上调参。

---

## 11. 产物与可追溯性

| 路径 | 内容 |
|---|---|
| `evidence/bench/masknet_phase01/split.json` | 切分、Phase 1 batch、封存测试 ID 哈希 |
| `evidence/bench/masknet_phase01/phase0_checks.json` | 30 对一致性、梯度、冻结、历史 checkpoint 元数据 |
| `evidence/bench/masknet_phase01/train_log.csv` | 400 步逐项日志 |
| `evidence/bench/masknet_phase01/checkpoints/` | init、100/200/300、final |
| `evidence/bench/masknet_phase01/eval_records.json` | 968 条逐片段记录 |
| `evidence/bench/masknet_phase01/eval_summary.json` | 汇总、配对差、bootstrap、退化、直方图 |
| `evidence/bench/masknet_phase01/analysis_metrics.json` | 派生指标与 headline |
| `evidence/bench/masknet_phase01/figures/` | 10 张图 |
| `evidence/bench/masknet_phase01/README.md` | 证据包说明 |
| `evidence/bench/masknet_phase01/checksums.sha256` | 本目录文件校验和 |

复核：

```bash
cd algorithms/a045/evidence/bench/masknet_phase01
sha256sum -c checksums.sha256
```

---

## 12. 明确不声称

1. 不声称这是作者官方 MaskNet，或复现了作者未公开的结构、权重、训练配方。
2. 不声称复现论文数值（图、TPR@1%FPR、14 条件、消融）。
3. 不把本单批 pilot 写成“训练收敛”“模型有效”或“自适应路由有效”。
4. 不把 4 位验证说话人的结果写成统计结论或论文级泛化。
5. 不报告任何阈值、TPR 或 FPR；不声称 1% FPR 可达。
6. 不把“P 通道被关闭后 SNR 提高”解释为自适应路由的质量增益；这是丢弃一路水印的副作用。
7. 不使用测试集、校准集做训练、早停、基线选择或阈值调整。
8. 不修改官方 AudioSeal/PerTh 权重；不训练生成器/检测器；不训练 MaskNet 之外的大模型。
9. 不把历史诊断 `masknet.pt` 当作本实现的初始化或对照；它只用于 Phase 0 的结构元数据核验。
10. 不影响 A095；不提交 PR。