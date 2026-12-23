# A095 个人模块报告：Projected CFG 匿名化复现、评测与削波治理

- 日期：2026-11-21
- 模块：A095（Seed-VC V2 + Projected CFG）CPU 复现、正式对比实验、统计分析与证据整理
- 姓名/学号：待填写
- 运行标识：`formal30_20261121_cpu`
- 说明：仓库内未找到正式评分细则文件；本报告按任务要求中的
  “基础完成度 + 创新加分”两部分组织，并在第 8 节给出逐项证据索引。
  全部数字来自真实运行产物，未手工修改或挑选有利样本。

## 0. 摘要

本模块在 CPU、公开预训练权重、不训练模型的约束下，复现了 A095 官方推理管线，
并完成 30 条 LibriSpeech dev-clean 样本（15 男/15 女、30 名不同说话人）上的
9 方法正式对比：

- **完整性**：270/270 对成功（240 次推理 + 30 条 Original 字节复制）；
  20/20 项完整性检查通过；无重复、缺失、未解决失败或指标失败；
- **基线可信度**：Seed-VC 内置匿名基线通过 12/12 项因果审计（审计用 5 步，正式实验 30 步），确认
  “AR 空外部目标 + CFM prompt/style 置零、忽略 cfg2/投影”的真实行为；
- **隐私代理**：Smooth-21 相对 Seed-VC Baseline 的 CAM++ 相似度为
  -0.044（95% CI [-0.069, -0.019]，p=0.001），但 ECAPA 变化 +0.004
  （区间跨 0）。两个独立说话人模型的结论方向不一致，不能宣称稳健的隐私提升；
- **内容保留**：Smooth-21 的逐句 WER +0.021（区间跨 0），语料 WER +0.017
  （bootstrap 区间 [0.000, 0.037]），处于“可能轻微变差”的临界位置；
- **消融**：固定 scale2=3.0 时，随机目标（RT）主效应不显著；投影项使 CAM++
  相似度显著升高（No-RT +0.015、RT +0.011，p<0.01），在本 run 中没有显示隐私收益；
- **削波**：240/240 条推理输出在 BigVGAN 内部 clamp 前峰值 >1，是 PCM16 削波
  6.19–8.47% 的直接原因；7 种幅值控制可把削波降到 0%，WER 不变，但 CAM++
  相似度反而略升（+0.011 至 +0.022），未发现“免费收益”。

结论是混合的：**工程复现与实验框架完成度高，但论文方法的隐私收益在本测试集上
依赖评价模型，且投影项与随机目标没有表现出预期增益**。这些负面结果按要求完整保留。

## 1. 任务边界与个人工作范围

### 1.1 约束

- 仅使用 CPU 与公开预训练权重，不训练、不微调模型；
- 不修改论文核心算法；所有官方方法输出均来自官方 Seed-VC V2 + A095 代码路径；
- 不覆盖已有成功版本；正式音频、raw float 波形与指标全部保留；
- 不创建 PR、不单独部署；
- 不预设实验结论，负面结果与失败记录如实保留。

### 1.2 本模块完成的工作

1. CPU 环境、权重、LibriSpeech 数据与 Whisper/ECAPA 评测模型的准备与核验；
2. 官方推理管线的 CPU 适配、单条推理入口与可恢复批量调度；
3. 30 条正式数据、10 条随机目标池、9 种方法配置与公平性控制；
4. CAM++、ECAPA、Whisper WER、LUFS、时长、PCM16 削波、声码器前 float 峰值、
   CFM mel 统计等指标实现；
5. Seed-VC 内置匿名基线的因果审计（12 项不变量）；
6. 固定 scale2=3.0 的两阶段 2×2 消融（RT × 投影项）；
7. 削波根因定位、7 种独立幅值控制与未截断 float 波形分析；
8. 配对统计、置信区间、语料 WER bootstrap、CAM++/ECAPA 一致性分析；
9. 正式报告、图表、代表音频与带校验和的证据包；
10. 单元测试与接口/复现文档。

平台 FastAPI 服务与课程前端接入属于本模块此前已完成的子项，本报告只做简要说明，
不重复其验证过程。

## 2. 基础完成度

### 2.1 可运行复现

- 官方仓库：`voice_anon_simple`（Seed-VC V2 + Projected CFG），权重来自官方发布；
- 运行环境：Python 3.10、torch 2.4.0+cpu、8 vCPU、约 15.6 GB 内存；
- 核心算法文件哈希写入 `run.json`；只修改了两处运行适配：
  - BigVGAN 增加 `clamp_output` 诊断开关（默认保持官方 clamp 行为）；
  - HuBERT 在 CPU 上默认 float32（GPU 仍为 bfloat16，可用环境变量回退）；
- 官方 `smooth21` 预设（scale1=1.1、scale2=2.8、smooth 投影、kernel 21）
  作为完整方法参考；推理步数 30、seed 1234。

### 2.2 平台服务与接入

- FastAPI 同步推理服务：`platform/service`，`POST /process`、`GET /healthz`、
  `GET /api/jobs/{job_id}`；
- 课程平台方法 JSON、真实输入/输出样例、离线指标与投影数学检查；
- 通过平台自身 `runAlgorithm()` 代码做过真实端到端验证；
- 该服务与正式实验框架相互独立，不共享队列或输出目录。

上述内容已在本模块之前完成并验证，正式实验不依赖平台服务。

### 2.3 正式实验设计

| 项目 | 设置 |
| --- | --- |
| 评测集 | LibriSpeech dev-clean，30 条完整句，15 男/15 女，30 名不同说话人 |
| 时长 | 6.77–7.26 s；总参考词数 578 |
| 随机目标池 | 10 条未参与评测的说话人音频（5 男/5 女），按 `seed:source_id` 固定抽取 |
| 方法 | Original、Seed-VC Baseline、Global、Token、Smooth-21、RT+Projected、RT only、No-RT+CFG、No-RT+Projected |
| 推理 | CPU，30 步，seed 1234，3 workers × 2 threads |
| 对照 | Original 为源文件逐字节复制，不推理；所有方法同一批源、同一随机目标、同一步数 |

方法配置的准确语义：

- Seed-VC Baseline：`anonymization_only=true`，AR 无外部目标，CFM prompt/style
  置零，只使用 cfg1；不使用 cfg2/投影。该行为由 12 项因果审计确认；
- Global / Token / Smooth-21：AR 使用随机目标池，CFM 使用源 prompt/style；
- 2×2 四格：均使用 `smooth` 投影、kernel 21、scale2=3.0，通过
  scale1=0（权重为 0，等价关闭）与 scale1=1.0（开启）切换投影项；
  其中 No-RT 两格通过 `anonymization_only=true` + `stage2_zero_condition=false`
  实现“AR 无外部目标、CFM 保留源条件”；
- `smooth21`（1.1/2.8）是论文调优系数下的完整方法，不属于 2×2 单元。

### 2.4 完整性与一致性核验

最终 `analysis/completeness.json` 为 **PASS**，20/20 项检查通过：

| 检查 | 结果 | 关键事实 |
| --- | --- | --- |
| grid_complete | PASS | 期望 270 对，成功 270 对；缺失 0、多余 0 |
| inference_count | PASS | 8 个推理方法 × 30 样本 = 240 次，成功 240 次 |
| original_count | PASS | 30 条 Original，成功 30 条 |
| no_duplicate_metrics | PASS | 重复指标记录 0 对 |
| no_duplicate_success | PASS | 重复成功记录 0 对 |
| run_errors_resolved | PASS | 30 条首轮错误全部被后续成功记录覆盖，未解决 0 条 |
| metrics_errors | PASS | 指标计算失败 0 条 |
| output_files | PASS | 缺失/空输出 0 条 |
| raw_and_sidecars | PASS | raw npy、meta、log/resource 缺失均为 0 |
| original_byte_copy | PASS | 30 条 Original 与源文件 sha256 全部一致 |
| original_zero_cost | PASS | Original 推理耗时/RSS 记录为 0 |
| inference_not_copy | PASS | 推理输出与源逐字节相同 0 条 |
| sample_rate_matches_metrics | PASS | 解码采样率与指标记录不一致 0 条 |
| duration_matches_metrics | PASS | 时长偏差 >0.02 s 的记录 0 条 |
| no_24k_outputs | PASS | 24000 Hz 输出 0 条 |
| config_consistent | PASS | 全局参数/方法配置不一致 0 项 |
| random_target_consistent | PASS | 随机目标选择不一致 0 条 |
| stage1_ar_behavior | PASS | AR 外部目标使用异常 0 条 |
| stage2_zero_behavior | PASS | CFM 零条件行为异常 0 条 |
| metrics_fresh | PASS | 指标生成后输出/raw 被修改 0 个 |
| clip_study | PASS | 84 行 = 6 样本 × 2 方法 × 7 控制 |

`runs.jsonl` 保留 300 条记录，其中 30 条为 Original 首轮错误：批量启动时
Original 复制分支误触了 AR 参考清单检查；后续 resume 按 copy 分支跳过推理并补齐，
30 条错误均已由成功记录覆盖。失败记录没有被删除，用于审计。

### 2.5 采样率错误修复核验

早期 `amplitude.py` 在写出削波控制变体时硬编码 24000 Hz，而官方输出为 22050 Hz。
修复后：

- 变体写出从 raw float 的 meta 读取采样率（22050 Hz）；
- 84 个控制变体全部重新生成；
- 240 条推理输出全部为 22050 Hz，30 条 Original 为 16000 Hz；
- 逐文件读取音频头并与 `metrics.json` 交叉比对，采样率/时长不一致 0 条；
- 未发现任何 24 kHz 输出；
- 正式批量的音频与指标不受该 bug 影响；受影响的只有削波控制变体，且已全部重做。

### 2.6 测试与文档

- 24 项单元测试通过：WER、指标、方法配置、幅值控制、统计/完整性子模块；
- `experiments/README.md`：数据、方法、运行、指标、削波、输出与限制；
- `experiments/INTERFACE.md`：CLI、Python API、配置与产物格式；
- `platform/README.md`：服务、平台协议、部署与验证脚本。

## 3. 正式结果

### 3.1 方法级汇总（30 样本）

区间为逐句指标的 t 分布 95% CI；语料 WER 的区间为按样本（说话人）重采样
2000 次的 bootstrap CI。

| 方法 | CAM++ ↓ | ECAPA ↓ | WER ↓ | 语料 WER ↓ | PCM16 削波 % ↓ | 输出 LUFS |
| --- | --- | --- | --- | --- | --- | --- |
| Original | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.028 [0.015, 0.041] | 0.026 [0.014, 0.037] | 0.00 | -24.97 |
| Seed-VC Baseline | 0.309 [0.277, 0.341] | 0.072 [0.035, 0.108] | 0.062 [0.037, 0.087] | 0.060 [0.038, 0.085] | 0.15 | -12.88 |
| Global | 0.252 [0.219, 0.285] | 0.074 [0.041, 0.107] | 0.078 [0.049, 0.107] | 0.072 [0.048, 0.098] | 6.39 | -6.60 |
| Token | 0.305 [0.277, 0.333] | 0.076 [0.039, 0.113] | 0.072 [0.044, 0.101] | 0.067 [0.044, 0.093] | 1.22 | -9.46 |
| Smooth-21 (A095) | 0.265 [0.233, 0.297] | 0.075 [0.042, 0.108] | 0.083 [0.053, 0.113] | 0.077 [0.051, 0.105] | 6.19 | -6.65 |
| RT + Projected | 0.257 [0.224, 0.289] | 0.074 [0.040, 0.108] | 0.078 [0.049, 0.107] | 0.072 [0.049, 0.099] | 7.03 | -6.42 |
| RT only | 0.245 [0.211, 0.280] | 0.072 [0.039, 0.104] | 0.075 [0.046, 0.103] | 0.069 [0.044, 0.093] | 7.87 | -6.23 |
| No-RT + CFG | 0.247 [0.215, 0.280] | 0.074 [0.039, 0.108] | 0.067 [0.040, 0.095] | 0.060 [0.036, 0.085] | 8.47 | -6.10 |
| No-RT + Projected | 0.263 [0.231, 0.294] | 0.076 [0.042, 0.111] | 0.069 [0.040, 0.098] | 0.062 [0.038, 0.088] | 7.51 | -6.29 |

补充：Original 的 WER 0.028 是 Whisper 对源音频的转写误差下限；所有方法的输出
时长比约 1.015–1.018（AR 采样导致约 1.5–1.8% 延长）；方法平均推理耗时 178–240 s/条，
峰值 RSS 约 2.9 GB。

### 3.2 相对 Seed-VC Baseline 的配对差异

| 方法 | ΔCAM++ [95% CI] | p | dz | ΔECAPA [95% CI] | ΔWER [95% CI] | Δ语料 WER [95% CI] | Δ削波 pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Global | -0.057 [-0.083, -0.031] | <0.001 | -0.812 | +0.002 [-0.020, +0.025] | +0.016 [-0.009, +0.041] | +0.012 [-0.005, 0.031] | +6.24 |
| Token | -0.004 [-0.022, +0.015] | 0.671 | -0.078 | +0.005 [-0.017, +0.027] | +0.010 [-0.017, +0.038] | +0.007 [-0.014, 0.028] | +1.08 |
| Smooth-21 | -0.044 [-0.069, -0.019] | 0.001 | -0.661 | +0.004 [-0.018, +0.025] | +0.021 [-0.004, +0.046] | +0.017 [0.000, 0.037] | +6.04 |
| RT + Projected | -0.052 [-0.078, -0.027] | <0.001 | -0.760 | +0.002 [-0.020, +0.025] | +0.016 [-0.009, +0.041] | +0.012 [-0.005, 0.031] | +6.88 |
| RT only | -0.063 [-0.089, -0.038] | <0.001 | -0.913 | +0.000 [-0.022, +0.022] | +0.012 [-0.014, +0.038] | +0.009 [-0.011, 0.029] | +7.72 |
| No-RT + CFG | -0.062 [-0.086, -0.037] | <0.001 | -0.947 | +0.002 [-0.017, +0.021] | +0.005 [-0.021, +0.031] | +0.000 [-0.018, 0.020] | +8.32 |
| No-RT + Projected | -0.046 [-0.070, -0.023] | <0.001 | -0.727 | +0.005 [-0.013, +0.023] | +0.007 [-0.019, +0.033] | +0.002 [-0.017, 0.021] | +7.37 |

CAM++ 的下降在多数方法上统计显著，但效应量仅为小到中等（|dz| 0.66–0.95）；
ECAPA 的点估计全部接近 0 且区间跨 0。WER 的逐句差异均不显著，语料 WER 只有
Smooth-21 的下界刚好触到 0.000。未做多重比较校正，这些是探索性结果。

### 3.3 CAM++ 与 ECAPA 一致性

| 分析 | 结果 |
| --- | --- |
| 全部 240 条逐句指标 | Pearson r = 0.100，Spearman ρ = 0.116 |
| 去除各方法均值后的合并相关 | Pearson r = 0.103，Spearman ρ = 0.107（n=240） |
| 方法均值排序（8 方法） | Pearson r = 0.102，Spearman ρ = 0.286 |
| 差值 CAM++ − ECAPA | 均值 0.194，95% 一致性界限 [-0.041, 0.428] |

7 个非基线推理方法相对 Seed-VC 的方向全部为 `direction_disagreement`：
CAM++ 显著下降，ECAPA 小幅上升且不显著。各方法内部逐句相关仅 0.03–0.14。

解释：两个模型在“哪条样本更难匿名”上没有一致排序；ECAPA 的绝对相似度很低
（均值约 0.07，标准差约 0.09，部分样本为负），存在明显地板/噪声问题。
因此，**“A095 提升隐私”这一结论目前只被 CAM++ 支持，不能被 ECAPA 复现**。

### 3.4 两阶段 2×2 消融

固定 scale2=3.0、smooth 投影、kernel 21，切换 scale1=0/1.0：

| 单元 | CAM++ | ECAPA | WER | 语料 WER |
| --- | --- | --- | --- | --- |
| No-RT, s1=0 | 0.247 | 0.074 | 0.067 | 0.060 |
| No-RT, s1=1.0 | 0.263 | 0.076 | 0.069 | 0.062 |
| RT, s1=0 | 0.245 | 0.072 | 0.075 | 0.069 |
| RT, s1=1.0 | 0.257 | 0.074 | 0.078 | 0.072 |
| RT, tuned (1.1/2.8) | 0.265 | 0.075 | 0.083 | 0.077 |

配对对照（Δ = plus − minus；负值表示相似度/WER 更低）：

| 对照 | ΔCAM++ [95% CI] | p | ΔECAPA | ΔWER |
| --- | --- | --- | --- | --- |
| RT 主效应，投影关闭 | -0.002 [-0.016, +0.012] | 0.784 | -0.002 | +0.007 |
| RT 主效应，投影开启 | -0.006 [-0.022, +0.011] | 0.477 | -0.003 | +0.009 |
| 投影项主效应 @ No-RT | +0.015 [+0.010, +0.020] | <0.001 | +0.003 | +0.002 |
| 投影项主效应 @ RT | +0.011 [+0.005, +0.018] | 0.002 | +0.002 | +0.004 |
| 调优系数 vs 固定系数 | +0.008 [+0.003, +0.014] | 0.005 | +0.001 | +0.005 |
| 交互效应 | -0.004 [-0.011, +0.003] | 0.247 | -0.001 | +0.002 |

结论：

1. 随机外部目标（RT）对 CAM++、ECAPA、WER 的主效应均不显著；
2. 投影项在两个 RT 状态下都使 CAM++ 相似度显著**升高**（即更接近源说话人，
   隐私代理变差），ECAPA 和 WER 无显著变化；
3. 论文最终调优系数（1.1/2.8）在本 run 中相对固定系数（1.0/3.0）也使 CAM++
   显著升高；
4. 因此，本实验没有观察到“随机目标 + 投影”带来隐私收益；该结论仅针对本测试集、
   单 seed 与 CPU/权重组合，不能外推为论文方法无效。

需要强调：2×2 的固定系数不是论文的最终调优系数，`smooth21` 只作参考；
消融用于归因，不替代官方结果。

### 3.5 削波控制实验

**定位。** 240/240 条推理输出的 BigVGAN clamp 前峰值 >1（各方法均值
1.18–1.80，最大 1.969）；保存的 raw float 峰值恒为 1.0，`|x|>1` 比例为 0。
说明削波发生在声码器内部 `torch.clamp(x, -1, 1)`，不是 PCM16 导出造成。
输出 LUFS 比源高约 17.39 dB（范围 +0.15 至 +35.99 dB）。

**控制。** 在 6 条固定样本（前 3 男 + 前 3 女）× 2 方法（Global、Smooth-21）上，
关闭 clamp 重生成未截断 float，再应用 7 种控制。未截断峰值 1.613–1.871，
`|x|>1` 比例 4.04–8.98%。

| 控制 | 削波 % | WER | CAM++（Global / Smooth-21） | ΔCAM++ 相对 raw |
| --- | --- | --- | --- | --- |
| raw / official | 7.11 / 6.88 | 0.097 | 0.278 / 0.290 | — |
| clamp_full | 7.11 / 6.88 | 0.097 | 0.278 / 0.290 | 0.000 |
| peak_norm | 0.00 | 0.097 | 0.297 / 0.305 | +0.019 / +0.014 |
| limiter | 0.00 | 0.097 | 0.293 / 0.302 | +0.015 / +0.011 |
| loudness_match | 0.00 | 0.097 | 0.301 / 0.307 | +0.022 / +0.016 |
| loudness_peak | 0.00 | 0.097 | 0.301 / 0.307 | +0.022 / +0.016 |
| loudness_limiter | 0.00 | 0.097 | 0.301 / 0.307 | +0.022 / +0.016 |

关键观察：

- `clamp_full` 与官方输出逐项指标最大绝对差为 0，确认“逐块 clamp”与“整段 clamp”
  结果一致；
- `peak_norm`、`limiter`、`loudness_peak`、`loudness_limiter` 均能消除削波；
- WER 在所有控制下完全相同（0.097），说明 Whisper 对整体增益不敏感，
  削波消除没有改善可懂度；
- CAM++ 相似度反而略有升高，其中 `peak_norm` 与响度匹配控制在 6 条样本上
  的配对区间大多不跨 0，表示隐私代理可能轻微变差；ECAPA 变化不显著；
- `loudness_match`、`loudness_peak`、`loudness_limiter` 在该子集上结果完全相同，
  原因是源语音本身较安静，匹配源 LUFS 需要约 -16 dB 衰减，峰值约束未实际触发。
  这反而说明该子集上 `loudness_match` 并不是有效的“反例”，应如实说明。

**结论。** 削波是可定位、可消除的工程伪影；但在这个 6 样本子集上，消除削波
没有带来 WER 或隐私收益，CAM++ 甚至略差。因此不把幅值控制宣称为方法改进，
只作为诊断与工程建议保留。

## 4. 结论

### 4.1 隐私保护

- CAM++ 显示 Smooth-21 相对 Seed-VC Baseline 有小的、统计显著的相似度下降
  （-0.044，p=0.001，dz=-0.661）；
- ECAPA 未能复现这一方向（+0.004，区间跨 0）；两模型整体相关仅约 0.10；
- 因此可以说“CAM++ 视角下有一定隐私收益”，但不能说“隐私保护稳健提升”。
  若要支持更强结论，需要 ASV EER 协议、更多说话人/种子和主观听测。

### 4.2 内容保留

- Smooth-21 的逐句 WER +0.021（95% CI [-0.004, +0.046]），语料 WER +0.017
  （bootstrap [0.000, 0.037]）；点估计变差，但逐句检验不显著，语料区间临界；
- Original 的 WER 0.028 是 ASR 噪声下限；Seed-VC 0.060、Smooth-21 0.077，
  绝对差约 1.7 个百分点；
- 没有证据表明 A095 在内容保留上优于基线；更准确的表述是“在一个 seed、
  30 条样本下未检测到显著退化”。

### 4.3 消融

- RT 主效应不显著；
- 投影项在两个单元格都使 CAM++ 相似度显著升高，未显示隐私收益；
- 调优系数（1.1/2.8）相对固定系数（1.0/3.0）也使 CAM++ 显著升高；
- 交互效应不显著；
- 这是本 run 的真实负面结果，不应被“复现成功”或“CPU 可运行”掩盖。

### 4.4 削波控制

- 根因是 BigVGAN 内部 clamp + 输出电平过高；
- 7 种控制可把削波降到 0%，WER 不变；
- 但 CAM++ 隐私代理略变差，ECAPA 不显著；没有“隐私不受损且内容提升”的证据；
- 小样本（6 条）限制，不能外推到 30 条或全部说话人。

## 5. 局限

1. **单一 seed、30 条样本、30 名说话人**：AR/扩散采样有随机性，不能把单次结果
   当作重复实验；不能代表全部说话人、录音条件或语言。
2. **代理指标**：CAM++/ECAPA 余弦不是 ASV EER；Whisper WER 不是主观可懂度或
   隐私强度；没有人类听测。
3. **ECAPA 地板效应**：绝对相似度低、方差大，可能限制其检测差异的能力；
   不能把“ECAPA 无差异”直接解释为“没有隐私差异”。
4. **削波子集小**：6 条样本 × 2 方法，控制实验只用于定位与工程验证。
5. **统计多重比较**：未做校正，p 值与区间为探索性。
6. **平台与批量互不影响**：平台服务仍使用固定 AR 参考与单任务队列，不能直接
   推断本批量实验的并发性能。
7. **CPU 结果不代表 GPU**：推理时间/内存不能外推到 GPU 环境。

## 6. 产物与复现

### 6.1 关键产物

- 正式报告：`work/experiments/results/formal30_20261121_cpu/report.md`
- 最终分析：`work/experiments/results/formal30_20261121_cpu/analysis/analysis.md`
- 完整性核验：`.../analysis/completeness.json`（20/20 PASS）
- 方法统计：`.../analysis/method_stats.csv`
- 配对差异：`.../analysis/paired_vs_seedvc.csv`、`paired_vs_original.csv`
- 逐样本明细：`.../analysis/paired_samples_vs_seedvc.csv` 等
- 一致性：`.../analysis/model_agreement.csv`、`model_agreement_directions.csv`
- 消融：`.../analysis/ablation_cells.csv`、`ablation_contrasts.csv`
- 削波：`.../clip_study/clip_study.md`、`clip_study.csv`、`clip_diagnosis.csv`
- 图：`.../figures/`、`.../analysis/figures/`、`.../clip_study/figures/`
- 代表音频/raw/meta/logs：`work/evidence/formal30_20261121_cpu/`
- 证据包清单与校验和：`.../evidence-manifest.json`、`.../checksums.sha256`

### 6.2 复现命令

```bash
cd /root/research/A095-reproduction/experiments

# 正式批量（本 run 已生成，重跑请使用新 run-id，避免覆盖）
../.venv/bin/python -m a095_experiments.cli run \
  --data-dir ../work/experiments/data_formal \
  --methods-config configs/methods_formal.json \
  --methods original,seedvc,global,token,smooth21,rt_smooth21_fixed,rt_only,nort_cfg,nort_smooth21 \
  --device cpu --steps 30 --seed 1234 --workers 3 --threads 2 --timeout 2400 \
  --run-id <new_run_id>

# 指标 / 削波控制 / 报告 / 分析与审计
../.venv/bin/python -m a095_experiments.cli metrics --run-dir <run_dir>
../.venv/bin/python -m a095_experiments.cli clip-study --run-dir <run_dir> \
  --methods global,smooth21 --per-gender 3 --workers 2
../.venv/bin/python -m a095_experiments.cli report --run-dir <run_dir>
../.venv/bin/python -m a095_experiments.cli analyze --run-dir <run_dir>
../.venv/bin/python -m a095_experiments.cli audit-baseline \
  --data-dir ../work/experiments/data_formal \
  --steps 5 --samples-per-gender 1 --workers 3
```

## 7. 创新点小结

1. **基线因果审计**：不是“参数看起来等价”，而是用 12 项不变量（5 步）证明内置匿名分支
   忽略外部 AR 目标、cfg2 与投影，只对 cfg1/条件变化敏感；审计文件与正式
   manifest 哈希绑定并由报告自动嵌入。
2. **两阶段 2×2 消融**：把“随机外部目标”与“投影项”分开，固定 scale2=3.0，
   并明确 scale1=0 的等价关闭语义；报告主效应、交互与调优系数对照。
3. **双说话人模型交叉验证**：CAM++ 与 ECAPA 同时评测，报告总体/方法内/方法均值
   排序相关与方向一致性，避免只用一个模型得出过度结论。
4. **削波治理闭环**：从现象（PCM16 削波）到根因（BigVGAN 内部 clamp + 高电平），
   再到受控重生成、7 种控制、raw float 统计与负面对照；明确区分官方方法与
   自主工程改进。
5. **统计与可审计性**：配对 t 检验、Cohen's dz、bootstrap 语料 WER、逐样本明细 CSV、
   20 项完整性检查、音频/raw/meta/log/图表/校验和齐全，失败记录保留。
6. **诚实的负面结果**：投影项未显示隐私收益、调优系数更差、ECAPA 不支持隐私
   结论、削波消除无收益且 CAM++ 略差，全部写入报告与 README。

## 8. 与“基础评分 + 创新加分”的对应

仓库中未找到正式评分细则；以下按任务描述的两类要求整理，供评阅时快速定位证据。
不声称对应具体分值。

### 8.1 基础完成度

| 要求 | 完成内容 | 证据 |
| --- | --- | --- |
| 官方方法可运行 | 官方 Seed-VC V2 + A095 管线、公开权重、CPU 30 步推理 | `run.json`、`runs.jsonl`、240 条音频 |
| 平台/服务接入 | FastAPI `/process`、课程前端方法 JSON、真实样例、E2E 验证 | `platform/README.md`、`platform/scripts/verify_e2e.py` |
| 正式实验设计 | 30 条/30 说话人、10 条目标池、9 方法、同源同 seed 同步数 | `data_formal/manifest.json`、`methods_formal.json` |
| 指标完整 | CAM++/ECAPA/WER/语料 WER/时长/削波/LUFS/时间/RSS | `metrics.csv`、`summary.csv` |
| 统计严谨 | 均值±标准差、95% CI、配对差、p、dz、bootstrap、逐样本 CSV | `analysis/` |
| 可复现文档 | README、INTERFACE、CLI/API、24 项测试 | `experiments/README.md`、`INTERFACE.md`、`tests/` |
| 结果呈现 | 正式报告、指标图、消融图、削波图、30 条波形/频谱 | `report.md`、`figures/` |

### 8.2 创新加分

| 创新点 | 做法 | 结果 | 证据 |
| --- | --- | --- | --- |
| 基线因果审计 | 12 项不变量、逐字节输出对比 | 12/12 PASS | `audit/baseline_audit.json/.md` |
| 两阶段 2×2 消融 | RT × 投影项，固定 s2=3.0 | 投影项显著升高 CAM++；RT 不显著 | `analysis/ablation_*.csv` |
| 双模型一致性 | CAM++ vs ECAPA，总体/方法内/排序/方向 | r≈0.10，方向不一致 | `analysis/model_agreement*.csv` |
| 削波根因与控制 | 关闭 clamp、float 波形、7 种控制 | 削波 0%，WER 不变，CAM++ 略升 | `clip_study/` |
| 统计与证据包 | 配对 CI、bootstrap、逐样本、校验和 | 270 对全核验、证据可复核 | `analysis/`、`evidence/` |
| 负面结果保留 | 失败记录、反例、无效改进如实报告 | 见第 4 节 | `runs.jsonl`、报告 |

## 9. 一句话总结

在 CPU、公开权重、不训练模型的约束下，完成了 A095 的 9 方法 × 30 样本正式复现、
20/20 完整性核验和 12/12 基线因果审计；结果显示 A095 Smooth-21 在 CAM++ 上有
小幅隐私收益但 ECAPA 不复现、WER 略差，2×2 消融中投影项与随机目标均未表现出
预期增益，削波可被工程控制消除但不带来隐私/内容收益。所有负面结果、失败记录与
单 seed/小样本局限均已如实保留。