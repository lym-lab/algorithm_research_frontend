# A045 MaskNet(A,P) Phase 0/1 — 独立重实现证据

- 身份：本项目基于论文公开描述独立重实现的轻量路由器；**不是作者官方 MaskNet，未加载作者权重**。
- 协议：[`docs/bench/MASKNET_PHASE01_PROTOCOL.md`](../../../docs/bench/MASKNET_PHASE01_PROTOCOL.md)（v1.1，训练前冻结）
- 报告：[`docs/bench/MASKNET_PHASE01_REPORT.md`](../../../docs/bench/MASKNET_PHASE01_REPORT.md)
- 命令：见 `command.txt`
- 日期：2026-11-27（UTC）
- 状态：`PHASE1_COMPLETED`

## 1. 运行摘要

| 项 | 值 |
|---|---|
| Phase 0 | **PASS**（30 对 PerTh 一致性、双通道梯度、冻结哈希、优化器审计） |
| 训练 | 400/400 步，321.574 s，未触发停止规则 |
| 评测 | 201.421 s，968 条记录（44 片段 × 11 候选 × 2 条件） |
| 总耗时 | 536.886 s（8.95 min），低于 3,300 s 上限 |
| 峰值 RSS | 2,408.9 MB |
| 冻结权重 | 训练前后 SHA-256 完全一致 |
| 优化器 | 仅路由器 8 个参数张量 / 11,090 个标量；与冻结参数无交集 |
| 测试集 | 未加载、未用于训练或调参 |
| calibration | 未使用 |
| 等价检查 | **未全部通过**（P public confidence 失败；其余 5 项通过） |
| 退化判定 | **`single_channel_suppressed=true`**；`A_all_one=true`、`P_all_zero=true` |

## 2. 核心结果（validation clean，40 条 / 4 位说话人）

| 候选 | A presence | A bit acc | P public | SNR dB | PESQ-WB | STOI |
|---|---:|---:|---:|---:|---:|---:|
| clean | 0.0061 | 0.3906 | 0.0270 | — | — | — |
| A_only | 1.0000 | 1.0000 | 0.0243 | 27.71 | 4.424 | 0.9985 |
| P_only | 0.0036 | 0.4031 | 1.0000 | 15.28 | 4.267 | 0.9935 |
| Parallel_A_P | 0.9993 | 1.0000 | 1.0000 | 14.99 | 4.179 | 0.9920 |
| Fixed_0.5_0.5 | 0.7558 | 0.9844 | 0.8176 | 21.01 | 4.411 | 0.9979 |
| Fixed_silence_gate | 0.7161 | 1.0000 | 0.9023 | 15.01 | 4.240 | 0.9922 |
| Learned_init | 0.7605 | 0.9859 | 0.8366 | 20.80 | 4.407 | 0.9978 |
| **Learned_final** | **1.0000** | **1.0000** | **0.0244** | **27.71** | **4.424** | **0.9985** |

`Learned_final` 与 `A_only` 逐项几乎相同：路由器把 `m_A` 饱和到 ≈1、`m_P` 压到 ≈0.0002。相对 Parallel 的配对差（speaker-cluster 2.5% 下界）：

| 指标 | 观察下界 | 预登记要求 | 判定 |
|---|---:|---:|---|
| A presence | +0.00015 | ≥ −0.02 | PASS |
| P public confidence | **−0.99528** | ≥ −0.02 | **FAIL** |
| A bit accuracy | 0.00000 | ≥ −0.005 | PASS |
| SNR 增益 | +10.11283 dB | ≥ +1.0 dB | PASS |
| PESQ-WB | +0.14296 | ≥ −0.1 | PASS |
| STOI | +0.00558 | ≥ −0.01 | PASS |

结论：质量与 AudioSeal 指标改善/持平，但 PerTh 通道被完全牺牲；**这不是满足预登记非劣边界的自适应路由**。

## 3. 文件

| 文件 | 内容 |
|---|---|
| `split.json` | 20/4/6 说话人切分、Phase 1 batch、封存测试 ID 哈希 |
| `config_resolved.json` | 实际运行配置 |
| `phase0_checks.json` | 冻结哈希、30 对 PerTh 一致性、A/P 梯度、历史 checkpoint 元数据 |
| `train_log.csv` | 400 步逐项损失、梯度、掩码、SNR、检测分数 |
| `checkpoints/` | `router_init.pt`、`router_step_0100/0200/0300.pt`、`router_final.pt` |
| `eval_records.json` | 968 条逐片段原始分数与掩码统计 |
| `eval_summary.json` | 汇总、配对差、bootstrap、退化标志、掩码直方图 |
| `analysis_metrics.json` | 派生指标与 headline 表 |
| `run_meta.json` | 状态、环境、冻结前后哈希、优化器审计、耗时 |
| `figures/` | 10 张图（损失、梯度、掩码、检测、基线、直方图、配对差） |
| `checksums.sha256` | 本目录全部文件（不含自身） |

## 4. 校验

```bash
cd algorithms/a045/evidence/bench/masknet_phase01
sha256sum -c checksums.sha256
```

## 5. 非声明

- 不声称这是作者官方 MaskNet，或复现了作者未公开的结构、权重、训练配方。
- 不声称论文数值、TPR@1%FPR、14 条件或论文级泛化。
- 不把本单批 pilot 写成“训练收敛”或“自适应路由有效”。
- 不报告任何阈值、TPR 或 FPR；calibration 与 test 均未参与。
- 本结果只说明：在自设路由器、自设损失权重、4 条固定片段、400 步的 Phase 1 配置下，训练塌缩为 A-only；正式训练条件未满足。