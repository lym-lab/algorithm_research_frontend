# A045 MaskNet(A,P) Phase 0/1 协议（冻结版）

- 版本：`a045-masknet-phase01-protocol-v1`
- 冻结时间：2026-11-27（UTC）
- 适用对象：A045 独立重实现的轻量 MaskNet(A,P) 路由器
- 论文：*Multiplexing Neural Audio Watermarks with Adaptive Routing*（arXiv 2511.02278 v3，SLT 2026）
- 身份声明：**本协议及全部 Phase 0/1 产物都是基于论文公开描述的独立重实现，不是作者官方 MaskNet，也不加载、不冒充作者权重。**
- 执行边界：只运行 Phase 0 与 Phase 1；不启动 Phase 2/3；不下载大型数据集；不租 GPU；不修改官方 AudioSeal/PerTh 权重；不覆盖既有实验；不影响 A095；不提交 PR。

本协议在 Phase 1 训练开始前冻结。下文的验证指标、允许下降幅度、独立校准协议和停止规则均为**预先登记**，训练后不得以提高结果为目的修改。

---

## 1. 身份与来源边界

### 1.1 论文公开细节

以下内容来自论文正文/公式，属于公开描述：

- Eq.5 的样本级双通道路由：`x_tilde = x + m_A * delta_A + m_P * delta_P`。
- 冻结 AudioSeal 与 PerTh 的生成器/检测器，只训练路由器。
- Eq.6 的总损失由检测损失、波形 MSE、quiet loss、reg loss 组成。
- Eq.7 的 513 采样点滑动盒式包络与 0.01 幅度阈值。
- Eq.8 的正则系数 `0.001 * E[m_A] + 0.1 * E[m_P]`。
- Eq.9 在加性高斯噪声信道上计算检测损失，AudioSeal 用 BCE，PerTh 用置信度。
- 论文报告 TPR@1%FPR（14 种条件）和 LibriSpeech train-clean 训练数据。

### 1.2 论文未公开、本实现自行设计的细节

论文没有给出可直接复现作者 MaskNet 所需的全部信息。以下参数是本项目自行设计，并已写入配置 `masknet_ap/configs/phase01.json`：

| 项目 | 本实现选择 | 说明 |
|---|---|---|
| 路由器结构 | 1D-CNN：`Conv1d(1→24,k=9) → ReLU → Conv1d(24→24,k=9) → ReLU → Conv1d(24→24,k=9) → ReLU → Conv1d(24→2,k=9) → sigmoid` | 论文只公开“轻量网络”和双通道掩码 |
| 参数量 | 11,090 | 随机初始化；最后一层 bias 置零 |
| 与历史诊断配置的关系 | 历史项目诊断配置为 32/3/15；本协议刻意改为 24/4/9 | 避免与历史 `masknet.pt` 混淆；两者都不是作者结构 |
| 损失权重 | `λ_A=1, λ_P=1, λ_w=20, λ_q=2, λ_r=1` | 论文未公开 λ |
| 波形 MSE | 按载体功率归一化，同时记录原始 MSE | 数值条件化，属于自行设计 |
| 噪声信道 | 每步固定 20 dB 加性高斯噪声 | 论文未公开训练 SNR 分布 |
| 优化器 | AdamW，lr 1e-3，cosine 到 1e-4，weight decay 0，梯度裁剪 1.0 | 自行设计 |
| 训练规模 | 4 条固定训练片段，4 s 中心裁剪，batch=4，400 步，seed=123 | 单批过拟合实验，不是论文规模 |
| AudioSeal 检测损失 | 仅正样本 BCE（target=1） | 论文未公开负样本采样方式 |
| 数据切分 | 本项目 20/4/6 说话人切分，LibriSpeech dev-clean | 论文用 train-clean；本项目不声称同分布 |
| PerTh 可微路径 | torchaudio 16→32 kHz 重采样 + 内部 `ap.signal_to_magphase` + decoder | 公开评分接口使用 librosa；差异见 §5 |

### 1.3 权重与代码身份

- **不加载作者 MaskNet 权重**：公开 Release/HF 中没有论文 `MaskNet(A,P)` 权重；可行性评估已确认 HEAD/HF 仅含 presence 检测，历史 `masknet.pt` 是本项目的历史诊断 checkpoint（saturated `MaskNet_AT_P`），不是作者权重。
- Phase 0 只读取历史 checkpoint 的**元数据**（文件 SHA-256、张量形状、参数量）用于结构性区分；不会把其 state dict 载入新路由器，也不会用于训练。
- 新路由器参数量 11,090，历史诊断 checkpoint 参数量不同，结构不同；Phase 0 记录两项 state 摘要。
- 官方 AudioSeal 与 PerTh 参数在 Phase 0 前被 `requires_grad_(False)` 并记录 state SHA-256；训练前后必须完全一致。

---

## 2. 数据切分（四向，测试封存）

数据源：`data/bench/manifest.json`（SHA-256 `38159a01…f5011`），LibriSpeech dev-clean，CC BY 4.0。

只使用其中的 300 条 `calibration_negative` 划分训练/验证/校准；10 位既有测试说话人的 30 条 test positives + 100 条 test negatives 保持封存。

### 2.1 切分规则（哈希排序，非挑选）

对每个性别（M/F）分别处理 15 位校准说话人：

1. 以 `SHA256("a045-masknet-phase01-split-v1|speaker|<gender>|<speaker_id>")` 排序。
2. 前 10 位 → train，接下来 2 位 → validation，最后 3 位 → calibration。
3. 每条说话人的 10 条片段全部随说话人进入对应 split。

结果（已复核）：

| split | 说话人数 | 片段数 | 说话人 ID |
|---|---:|---:|---|
| train | 20 | 200 | 174, 422, 652, 1272, 1673, 1988, 1993, 2035, 2078, 2277, 2412, 2803, 2902, 3000, 3081, 3536, 3752, 5338, 5536, 5895 |
| validation | 4 | 40 | 84, 251, 2428, 3576 |
| calibration | 6 | 60 | 777, 1462, 1919, 2086, 3170, 3853 |
| test（封存） | 10 | 30 正 + 100 负 | 5694, 6241, 6295, 6313, 6319, 6345, 7850, 7976, 8297, 8842 |

封存测试 ID 清单的 SHA-256 为 `e470948f…e646ca`（完整值记录在 `split.json`）。测试音频路径不写入 `split.json`，`load_wave_record()` 对首目录含 `test` 的路径直接拒绝。

审计项（`build_split` 内断言）：

- 说话人集合在 train/validation/calibration/test 之间互不相交；
- 片段 ID 在四向之间互不相交；
- 300 条被使用的 wav 逐文件 SHA-256 校验通过；
- calibration 与 validation 片段不进入 Phase 1 固定 batch；
- test 从未被加载、训练或调参。

### 2.2 Phase 1 固定 batch

在 train 的 20 位说话人中，按 `SHA256("...|phase1-speaker|<gender>|<speaker_id>")` 取每性别前 2 位；每位说话人取 `duration >= 4 s` 中哈希排序最低的一条。得到：

| 片段 ID | 说话人 | 性别 | 原始时长 |
|---|---|---:|---:|
| `calibration_negative:1673-143397-0000` | 1673 | F | 9.350 s |
| `calibration_negative:2277-149874-0014` | 2277 | F | 8.600 s |
| `calibration_negative:2803-161169-0013` | 2803 | M | 11.510 s |
| `calibration_negative:3752-4944-0066` | 3752 | M | 7.125 s |

四条统一取 4.0 s 中心裁剪（64,000 采样点，16 kHz）。这些片段**只用于 Phase 1 单批过拟合**；验证集 40 条来自另外 4 位未参与训练的说话人。

### 2.3 校准集

6 位说话人 / 60 条负样本在 Phase 1 中完全不使用。它们只留给未来独立校准协议（§8），不参与损失、早停、基线选择或阈值选择。

---

## 3. 路由器与损失

### 3.1 路由器

- 输入：载体 `x`，形状 `(B,1,T)`，16 kHz。
- 输出：两个样本级掩码 `m_A, m_P`，形状 `(B,2,T)`，sigmoid 后取值 `[0,1]`。
- 所有卷积使用 `padding=k//2`，输出长度等于输入长度。
- 最后一层卷积 bias 初始化为 0；其余参数随机初始化（seed=123）。
- 参数量固定为 11,090；Phase 0 记录 state SHA-256。

### 3.2 路由（Eq.5）

`y = clamp(x + m_A * delta_A + m_P * delta_P, -1, 1)`

其中 `delta_A` 为官方 AudioSeal 生成器残差（`get_watermark` 后按 `[-1,1]` 裁剪再减去 `x`），`delta_P` 为 PerTh 水印残差。两个残差在训练前用官方模型一次性预计算，训练期间冻结。

额外记录**裁剪前**越界比例 `clip_fraction_pre = mean(|x + m_A δ_A + m_P δ_P| > 1)`；`clip_fraction_after` 恒为 0（因为已 clamp），仅作核对。

### 3.3 损失（Eq.6–9）

总损失：

`L = λ_A * L_det,A + λ_P * L_det,P + λ_w * L_wav + λ_q * L_quiet + λ_r * L_reg`

- `L_det,A`：AudioSeal detector 的正样本 presence BCE，target=1。
- `L_det,P`：`1 - mean(clip(c_P, 0, 1))`，`c_P` 为 PerTh 内部可微 decoder 置信度。
- `L_wav`：`MSE(y, x) / mean(x^2)`（归一化），同时记录原始 MSE。
- `L_quiet`：先算 `env = avg_pool1d(|x|, 513, stride=1, padding=256)`，令 `q = clamp((0.01 - env)/0.01, min=0)`，再算 `mean((m_A + m_P) * q)`。
- `L_reg`：`0.001 * mean(m_A) + 0.1 * mean(m_P)`。

检测损失在**加噪后**的波形上计算。噪声为每步独立采样的加性高斯噪声，按每条片段当前信号功率缩放到 20 dB SNR（`noise_scale` 按片段计算）；训练和 GN20 评测均使用 20 dB。

---

## 4. Phase 0：冻结、梯度与一致性门

Phase 0 在任何优化器更新之前执行，必须全部通过，否则停止 Phase 1。

### 4.1 冻结检查

对官方 AudioSeal generator、AudioSeal detector、PerTh net：

1. `eval()`；
2. 所有参数 `requires_grad_(False)`；
3. 记录 state SHA-256（含 buffers）；
4. 训练结束后重新计算 SHA-256，必须与 Phase 0 前逐项相等；
5. 记录冻结参数总数；
6. 优化器参数集合必须**恰好等于**路由器可训练参数集合，且与冻结参数集合交集为空。该检查在优化器创建时执行并在 `run_meta.json` 中记录，不再使用“路由器参数等于路由器参数”的恒真检查。

### 4.2 两路梯度检查

在 4 条固定训练片段上：

- 构造 `y = route(x, δ_A, δ_P, router(x))`，加 20 dB 噪声；
- 分别对 AudioSeal BCE 和 PerTh confidence loss 求 `∂L/∂y`，两者范数都必须 `> 1e-8`；
- 对总损失求路由器全部参数梯度，所有梯度有限；最后一层权重中 A/P 两个输出通道的梯度范数都必须 `> 1e-8`；
- 记录每个参数梯度范数、总损失各分量、初始 presence、bit accuracy、P 置信度、裁剪前越界比例。

### 4.3 PerTh 可微路径与公开评分接口一致性

- **训练/内部路径**：`torchaudio.functional.resample(y, 16000, 32000)` → `perth_net.ap.signal_to_magphase` → `perth_net.decoder`，取 raw 置信度。
- **公开路径**：`PerthImplicitWatermarker.get_watermark(..., sample_rate=16000, round=False)`，内部使用 librosa polyphase 重采样、`signal_to_magphase`、decoder，并对输出 `clip(0,1)`。
- **控制路径**：用 librosa polyphase 重采样到 32 kHz，再走内部 `ap.signal_to_magphase` + decoder。该路径用来把“重采样器差异”与“decoder/接口差异”分开。

比较口径统一为 `clip(0,1)` 后的均值。Phase 0 在 6 条片段 × 5 种波形（clean、Parallel、router_init、Parallel+GN20、router_init+GN20）上测量，共 30 对：

| 量 | 预登记容差 | 说明 |
|---|---|---|
| 内部 torchaudio 路径 vs 公开路径，平均绝对差 | ≤ 0.002 | 主要应是重采样器差异 |
| 内部 torchaudio 路径 vs 公开路径，最大绝对差 | ≤ 0.01 | 单点最坏情况 |
| 内部 torchaudio 路径 vs 公开路径，Pearson r | ≥ 0.999 | 排序/线性一致性 |
| librosa 控制路径 vs 公开路径，最大绝对差 | ≤ 1e-5 | 应接近机器精度；验证 decoder/接口一致 |

**协议冻结前的开发期探测**（2 条片段 × 3 种波形，不属于 Phase 0 证据）：librosa 控制路径与公开路径的差为 0；torchaudio 路径与公开路径的最大绝对差为 `4.53e-5`，平均绝对差约 `3e-5`。**v1.1 加入 GN20 一致性变体后的预运行 Phase 0**（6 条片段 × 5 波形，30 对，非正式证据）测得 torchaudio 路径 vs 公开路径的平均绝对差 `3.64e-5`、最大绝对差 `3.36e-4`、Pearson `0.99999998`；librosa 控制路径仍为精确 0。因此上述容差约为实测值的 5–50 倍，不是看到 Phase 0 结果后临时放宽的。

如果 Phase 0 超出容差，停止训练并报告差异来源；不得静默改用另一条路径或放宽阈值。训练使用可微路径，评测同时报告 internal（raw 与 clipped）和 public，二者差值写入每条记录。

---

## 5. Phase 1：单批过拟合实验

### 5.1 训练

- 固定 batch：§2.2 的 4 条片段，4 s 中心裁剪；训练中不换样本、不做数据增强。
- 400 步；每步重新采样高斯噪声（20 dB）；AdamW + cosine（1e-3 → 1e-4）；梯度裁剪 1.0；seed=123。
- 每步写 `train_log.csv`，字段包括：总损失、四个损失分量、学习率、总梯度范数、最后一层 A/P 通道梯度范数、两通道 mask 的 mean/std/min/max、A/P 掩码相关系数、实际 SNR、裁剪前/后越界比例、噪声尺度、AudioSeal presence、AudioSeal payload bit accuracy、PerTh raw/clipped 置信度、耗时。
- 每 100 步保存 checkpoint（含优化器状态）；第 0 步保存 `router_init.pt`；结束保存 `router_final.pt`。
- 训练预算：`max_seconds=3300`，其中训练循环上限为 `3300 - 600 = 2700 s`（45 min），低于 1 h 的 Phase 1 训练上限；剩余时间预留给评测。总耗时单独记录，不能把“训练 45 min”写成“总耗时 45 min”。

### 5.2 停止规则

满足任一条件立即停止并记录：

1. 总损失或梯度出现 NaN/Inf；
2. 第 20 步后总梯度范数为 0；
3. 冻结模型 state SHA-256 与 Phase 0 不一致；
4. 优化器包含非路由器参数或与冻结参数重叠；
5. 一致性门失败；
6. 达到 2700 s 训练预算（合法停止，记录 `stopped_by_budget=true`，仍可用当前权重评测）。

若训练后 `Learned_final` 在训练集上出现全零、全一、常量或单通道塌缩，则记为**训练退化**；仍评估基线并如实报告，不把该结果当作“自适应路由有效”。

---

## 6. 评测与基线（预先登记）

### 6.1 候选

每条片段、每个条件独立评分：

1. `clean`（无水印）
2. `Zero`（零掩码）
3. `A_only`（m_A=1, m_P=0）
4. `P_only`（m_A=0, m_P=1）
5. `Parallel_A_P`（m_A=m_P=1）
6. `Fixed_0.5_0.5`
7. `Fixed_0.75_0.25`
8. `Fixed_0.25_0.75`
9. `Fixed_silence_gate`（513 点包络 ≥ 0.01 时双通道为 1，否则为 0）
10. `Learned_init`（随机初始化路由器）
11. `Learned_final`（Phase 1 结果）

条件：`clean` 与 `GN20`（20 dB 加性高斯噪声；与训练同 SNR，但噪声 seed 固定且按片段/条件配对，所有候选共享同一噪声）。PESQ/STOI 只在 clean 条件计算。

集合：train 4 条（过拟合检查）与 validation 40 条（4 位未参与训练的说话人）。calibration 与 test 不参与 Phase 1 评测。

### 6.2 指标

- AudioSeal presence（均值；另记 p10/p90）。
- AudioSeal payload bit accuracy；另记 16 位全对率。
- PerTh 置信度：internal raw、internal clipped、public；以及 internal−public。
- 波形 SNR（定义：`10 log10(mean(x^2)/mean((y-x)^2))`；零残差记为 `null`，不写成 300 dB）。
- clean 条件：PESQ-WB、STOI。
- 裁剪前越界比例。
- 掩码退化指标：A/P 均值、饱和比例（>0.99）、静音比例（<0.01）、常量性、A/P 相关系数；全零/全一/单通道/双通道相同标志。

### 6.3 主要比较与允许下降幅度

主比较：`Learned_final` vs `Parallel_A_P`，validation clean，逐片段配对。

预先登记的等价/非劣边界（全部以 **speaker-cluster bootstrap 的 2.5% 下界**判定，4 位验证说话人，5000 次重采样）：

| 指标 | 允许下界（Learned_final − Parallel） | 判定 |
|---|---:|---|
| AudioSeal presence | ≥ −0.02 | 下界不低于 −0.02 才算非劣 |
| PerTh public confidence | ≥ −0.02 | 下界不低于 −0.02 才算非劣 |
| AudioSeal bit accuracy | ≥ −0.005 | 下界不低于 −0.005 才算非劣 |
| 波形 SNR 增益 | ≥ +1.0 dB | 下界至少 +1 dB 才算质量改善 |
| PESQ-WB | ≥ −0.1 | 下界不低于 −0.1 才算非劣 |
| STOI | ≥ −0.01 | 下界不低于 −0.01 才算非劣 |

同时报告配对样本 bootstrap 95% CI 和逐说话人均值，但**不以“差异不显著”作为检测性能未下降的证据**。只有上表下界全部达标，才可写“在该 4 说话人验证集上满足预登记非劣/增益边界”；否则写“未满足”，不得用“趋势良好”替代。

由于只有 4 位验证说话人，speaker-cluster 区间很粗；该结果是单批过拟合 pilot 的泛化探针，不是论文级结论，也不是模型选择依据。

---

## 7. 结果分级（防止过度解读）

- **Level 0（管线可用）**：Phase 0 全过；训练无 NaN；冻结未变；checkpoint/日志/校验和齐全。
- **Level 1（单批拟合）**：训练损失下降，且训练集掩码未退化；只说明优化管线能拟合 4 条固定片段。
- **Level 2（验证非劣）**：§6.3 六个下界全部通过；只说明在这 4 位验证说话人、这些基线和 20 dB 噪声下满足边界。
- **Level 3（质量增益）**：Level 2 且 SNR 增益下界 ≥ +1 dB、PESQ/STOI 非劣；仍不是论文复现。
- **Level 4（论文级）**：不在本阶段；需要论文规模数据、独立校准、TPR@1%FPR、14 条件基准和作者权重。本阶段明确不声称达到。

---

## 8. 独立校准协议（预登记；Phase 1 不执行）

Phase 1 只报告 raw scores，**不计算阈值、TPR、FPR**。未来若进入独立校准阶段，必须遵守：

1. 只用 calibration split 的 6 位说话人 / 60 条负样本拟合阈值；validation/test 不参与阈值选择。
2. AudioSeal presence 与 PerTh confidence 分别校准；不得把两个分数拼接后在同一负样本集上反复调参。
3. 目标 FPR 预设为 5%（不是 1%）。在 60 条负样本上取经验分位数，并报告 Clopper–Pearson 区间。
4. **60 条负样本无法支持 TPR@1%FPR**：即使 0/60 假阳性，Clopper–Pearson 95% 上界约 4.9%，不能声称 1% FPR。任何 TPR@1% 的表述都禁止，除非有足够独立负样本和区间证据。
5. 正样本与负样本必须来自未参与训练的独立说话人；测试集保持封存，校准后只评一次。
6. 报告 TPR 时同时报告 FPR 的区间和样本量；不得只报点估计，不得用“差异不显著”代替区间。
7. 若校准后 TPR 提高但 FPR 同时增加，必须如实说明代价，不得宣称无代价改进。

---

## 9. 产物、可追溯性与校验和

输出目录：`evidence/bench/masknet_phase01/`（运行前必须为空；runner 拒绝覆盖非空目录）。

| 文件 | 内容 |
|---|---|
| `split.json` | 四向切分、Phase 1 batch、封存 test 的 ID 哈希与计数 |
| `config_resolved.json` | 本次运行实际使用的完整配置（含命令行覆盖） |
| `command.txt` | 完整命令行 |
| `phase0_checks.json` | 冻结哈希、两路梯度、掩码统计、PerTh 三路一致性、历史 checkpoint 元数据 |
| `train_log.csv` | 每步训练日志 |
| `checkpoints/router_init.pt` | 随机初始化状态 |
| `checkpoints/router_step_*.pt` | 每 100 步（含优化器状态） |
| `checkpoints/router_final.pt` | 最终状态 |
| `eval_records.json` | 每条片段 × 候选 × 条件的逐条原始分数与掩码统计 |
| `eval_summary.json` | 汇总、配对差值、bootstrap 区间、等价检查、退化标志、掩码直方图 |
| `run_meta.json` | 状态、环境、权重哈希、冻结前后哈希、优化器审计、耗时、非声明字段 |
| `figures/` | 由分析脚本生成的损失/梯度/掩码/基线图 |
| `checksums.sha256` | 上述文件（可选含图像）的 SHA-256 |

`run_meta.json` 必须显式记录：

- `test_used=false`、`test_loaded=false`、`test_used_for_training_or_tuning=false`；
- `calibration_used=false`；
- `official_weights_modified=false`；
- `authors_masknet_used=false`；
- `frozen_unchanged=true`；
- `optimizer.parameters_only_router=true`、`optimizer.overlaps_frozen=false`；
- `phase0_pass=true`；
- `structure`：新路由器参数量 11,090，历史诊断 checkpoint 参数量（Phase 0 记录）与 state 哈希不同。

本次协议冻结时记录的哈希：

| 对象 | SHA-256 |
|---|---|
| `masknet_ap/configs/phase01.json` | `12371ed3d64e21feb4c04d0f2215b7d8598bf168116bbd853e3d687bf3313be7` |
| `data/bench/manifest.json` | `38159a01519ceaead4b947f11ab2d0c38a71668eed633d1e51d30b9be25f5011` |
| `masknet_ap/model.py` | `962d817e63495a17166eb692dca07d63423c27ded747f49b995f55fb3e88eb0b` |
| `masknet_ap/losses.py` | `e0d0d13f7729830604d08cb16c65cfb7d6ea60caf2c027137041f590357d7221` |
| `masknet_ap/data.py` | `d8dbb511fe81d519666c59f0adce77c74edc584e7b6babbb607ccaba24e536d9` |
| `masknet_ap/runtime.py` | `e05896f17f4201eba74f8721e078cb635ad0a2ceef8f8df8d0b84d2741aa55f4` |
| `scripts/bench/train_masknet_phase01.py` | `9d57b85ce28c90457c1d2cd8ef231eeaa48411d5e5ce6c7649b87a514774adce` |

运行前会再次核对这些哈希；若代码或配置在冻结后发生变化，必须在报告中说明并重新冻结，而不是悄悄覆盖。

---

## 10. 明确不声称的内容

1. 不声称这是作者的官方 MaskNet，也不声称复现了作者未公开的结构/权重/训练细节。
2. 不声称复现论文数值（图、TPR@1%FPR、14 条件、消融）。
3. 不把单批过拟合（4 条片段、400 步）写成“训练收敛”或“模型有效”。
4. 不把 4 位验证说话人的结果写成统计结论或论文级泛化。
5. 不在 Phase 1 报告任何 TPR/FPR；不声称 1% FPR 可达。
6. 不把 internal 与 public PerTh 的微小差异隐藏；每条记录都保留两者及差值。
7. 不使用测试集、校准集做训练、早停、基线选择或阈值调整。
8. 不修改官方 AudioSeal/PerTh 权重；不训练生成器/检测器；不训练 MaskNet 之外的大模型。
9. 不把历史诊断 `masknet.pt` 的结果当作本实现的初始化或对照。
10. 不影响 A095；不提交 PR。

---

## 11. 协议变更记录

| 日期 | 版本 | 变更 |
|---|---|---|
| 2026-11-27 | v1 | 初次冻结：数据切分、路由器 24/4/9、损失权重、Phase 0 一致性容差、Phase 1 预算、基线、验证边界、校准限制、停止规则 |
| 2026-11-27 | v1.1 | 记录级补充，不改变训练/评测口径：Phase 0 一致性增加 GN20 变体（6 片段 × 5 波形 = 30 对），预运行实测值写入 §4.3；`run_meta.json` 增加初始化/最终 state hash 与“最终状态已改变”断言；修正总耗时须在评测后重算、优化器计数改为张量数/元素数两字段；runner 哈希更新为 `9d57b85c…` |

**冻结后原则**：只允许修 bug 和补充记录；任何影响训练/评测口径的改动都必须新开版本并在报告中列出，不能静默修改本文件或配置。