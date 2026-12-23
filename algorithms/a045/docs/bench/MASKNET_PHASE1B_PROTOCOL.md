# A045 MaskNet Phase 1b 定向诊断与修复协议 v1.0

- 冻结时间：2026-11-27T12:43:23Z
- 对象：本项目**独立重实现**的 11,090 参数 MaskNet(A,P) 路由器；不是作者官方 MaskNet，不加载作者权重。
- 前序：`MASKNET_PHASE01_PROTOCOL.md` v1.1、`MASKNET_PHASE01_REPORT.md`、`evidence/bench/masknet_phase01/`。
- 本轮目标：解释 Phase 1 的 A 饱和 / P 抑制，并判断是否存在兼顾双水印检测与音质的**单批可行**路由；不追求论文数值复现。

---

## 0. 封存与边界

- 阶段 11 原始目录 `evidence/bench/masknet_phase01/` 保持只读不覆盖；已建立 `evidence/bench/masknet_phase1b/archive/phase01_evidence.tar.gz` 与逐文件 SHA-256 清单。
- 本轮只使用训练切分中的 4 条固定片段和验证切分中的 4 位说话人 / 40 条片段。
- **不使用**正式测试集（10 位说话人 / 30 正 + 100 负）和 calibration 切分（6 位说话人 / 60 条）。
- 不下载数据集、不租 GPU、不修改官方 AudioSeal/PerTh 权重、不影响 A095、不提交 PR 或 push。
- 所有结果标注为“基于论文的独立重实现 + 项目自设实验”，单批结果只作训练可行性证据。

---

## 1. 预注册假设

| ID | 假设 | 可观测判别 |
|---|---|---|
| H1-reg | Eq.8 的 P 系数 0.1 是 A 系数 0.001 的 100 倍，等 λ 下持续把 `m_P` 压向 0 | 每项对 `m_P` 的梯度中 reg 占比高；reg 与检测梯度在 P 通道余弦为负 |
| H2-det | AudioSeal BCE 对 A 通道的梯度显著大于 PerTh 对 P 通道的梯度 | 末层 A/P 通道检测梯度范数比 > 2；加权后仍失衡 |
| H3-sat | 早期 A 上升 / P 下降后，sigmoid 进入饱和区，P 梯度进一步衰减 | 第 40–60 步后 P 通道梯度范数下降一个数量级以上；mask 方差趋零 |
| H4-tradeoff | 双检测提升与 SNR 存在真实权衡，但可能存在固定系数可行区间 | 固定系数扫描中存在同时满足检测与 SNR 下界的点 |

若 H1–H3 均成立而修复变体仍退化，则停止 MaskNet 训练研究并整理负结果。

---

## 2. 逐损失梯度诊断

在以下状态各做一次**不更新参数**的诊断：

1. 阶段 11 随机初始化（`router_init.pt`）；
2. 阶段 11 最终 checkpoint（`router_final.pt`）；
3. 每个 Phase 1b 变体的初始化与最终状态。

对 4 条训练片段、固定 20 dB 噪声种子，分别计算五个标量损失：

`L_A`（AudioSeal presence BCE）、`L_P`（PerTh `1 - c`）、`L_wav`（归一化波形 MSE）、`L_quiet`、`L_reg`。

每次计算：

- 对 `m_A`、`m_P` 的梯度：L2 范数、均值、正/负元素比例；
- 对末层权重 A 通道、P 通道及末层 bias 的梯度范数；
- 对共享 trunk（除末层外的全部参数）的拼接梯度范数；
- 两两损失项的梯度余弦（trunk 与末层整向量），以及 mask 通道上的符号冲突比例；
- 检测项组合 `L_det = L_A + L_P` 与其余项的冲突；
- 加权后各损失项对总梯度的相对贡献。

符号约定：`∂L/∂m > 0` 表示增大该掩码会增大损失（优化方向为减小掩码）；反之为负。

---

## 3. 固定 A/P 系数扫描

- 数据：仅 4 条固定训练片段（4 s 中心裁剪）。
- 网格：`alpha, beta ∈ {0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0}`，共 81 组；`m_A=alpha`、`m_P=beta` 全程恒定。
- 条件：clean 与 GN20；GN20 使用与评测一致的确定性种子。
- 指标：AudioSeal presence、A bit accuracy、PerTh public confidence、SNR；保存逐片段记录和均值。
- 预注册“固定系数可行点”：在 4 条训练片段的 clean 均值上同时满足
  - A presence ≥ Parallel 同批均值 − 0.02；
  - P public confidence ≥ Parallel 同批均值 − 0.02；
  - A bit accuracy ≥ 0.995；
  - SNR ≥ Parallel 同批均值 + 1.0 dB。
- 初始化选择规则：若存在可行点，取 SNR 最高者；并列时取 `min(A−下界, P−下界)` 最大者；再并列取最接近 `(0.75, 0.75)` 者。若不存在可行点，回退 `(0.75, 0.75)`。
- 该可行点只用于选择修复变体的初始化，**不是**泛化或非劣效结论。

---

## 4. 修复变体（全部 300 步、同一 4 片段、同一种子）

| 变体 | 改动 | 依据 | 归属 |
|---|---|---|---|
| `control_300` | 与 Phase 1 相同的损失/初始化，仅步数 300 | 同预算公平对照 | 论文公式重实现 |
| `det_norm` | `L_A/L_A0 + L_P/L_P0`，归一化常数在训练前冻结 | 消除两项初始量级差 | 自设训练技巧 |
| `balance_p8` | `lambda_P=8`，其余不变 | Phase 0 末层 A/P 梯度比 1.2969/0.1490≈8.7，向下取整防过冲 | 自设权重平衡 |
| `init_lr` | 末层权重 ×0.25；bias 置为 `logit(scan_A)`、`logit(scan_P)`；lr 5e-4 → 5e-5 | 从可行区内部初始化并减缓早期饱和 | 自设初始化/优化 |
| `min_floor` | 在 control 损失上增加 `10 × mean[(relu(0.10−mean_t m_A))² + (relu(0.10−mean_t m_P))²]` | 双通道最低掩码约束 | **独立改进变体，不属于论文公式** |

统一：AdamW、weight decay 0、grad clip 1.0、cosine 退火、20 dB Gaussian、batch 4、4 s、seed 123、noise seed 20261127、4 threads。

---

## 5. 单批筛选门槛（不放宽）

对每个变体的 `Learned_final`，在 validation clean（40 条 / 4 位说话人）上检查：

- **S1**：300/300 步完成，损失与梯度有限，无 NaN/零梯度停止；
- **S2**：训练与验证掩码均无 `A_all_zero`、`A_all_one`、`P_all_zero`、`P_all_one`、`single_channel_suppressed`、`channels_identical`；
- **S3**：验证 clean 上两通道均值均在 `[0.10, 0.90]`，且两通道 std 均 `> 1e-3`（避免常数路由冒充自适应）；
- **S4**：相对 Parallel 的六项非劣效下界全部通过，门槛与 Phase 1 完全相同：
  - A presence ≥ −0.02；
  - P public confidence ≥ −0.02；
  - A bit accuracy ≥ −0.005；
  - SNR 增益 ≥ +1.0 dB；
  - PESQ-WB ≥ −0.1；
  - STOI ≥ −0.01；
  区间使用 4 位验证说话人的 speaker-cluster bootstrap 2.5% 下界；
- **S5**：最终步末层 A、P 通道梯度范数均 > `1e-8`；
- **S6**：P public confidence 的提升不能由 A 残波单独解释：同批 `A_only` 的 P public 必须显著低于候选的 P public（候选 − A_only ≥ 0.5），且固定扫描中 P_only 的 P public 高于 A_only。

**判定规则**：

- 任一变体满足 S1–S6 → 报告“单批筛选通过、Phase 2 可行”，但立即停止，等待进一步批准；
- 全部变体失败 → 停止 MaskNet 训练研究，整理负结果；不再自动尝试新变体；
- 单批通过不等于泛化、统计非劣效或论文复现。

---

## 6. Phase 2 数据切分审查

- 只读 `build_split()` 的 20 train / 4 validation / 6 calibration 说话人与封存测试集；
- 复核四向说话人、话语 ID、WAV SHA-256 不相交；
- 报告训练时长、片段数、说话人数与论文 train-clean 规模的差距；
- 若现有数据不足，明确写出“不足以开展论文规模 Phase 2”；不擅自把 calibration 或 test 并入训练/验证；
- 本轮不下载 train-clean，不改变任何切分。

---

## 7. 预算与产物

- CPU 总预算 **3,600 s**，runner 在启动新阶段前检查剩余预算；超出则跳过未完成变体并记录 `budget_exhausted=true`。
- 保存：所有成功/失败变体的日志、checkpoint、损失/梯度/掩码曲线、扫描 CSV、诊断 JSON、评测逐样本记录、图表、报告、校验和。
- 不声称：论文数值复现、泛化性能、TPR/FPR、统计非劣效、作者官方 MaskNet。