# A045 MaskNet(A,P) Phase 1b — 独立重实现定向诊断证据

- 身份：本项目基于论文公开描述独立重实现的 11,090 参数路由器；**不是作者官方 MaskNet，未加载作者权重**。
- 协议：[`docs/bench/MASKNET_PHASE1B_PROTOCOL.md`](../../../docs/bench/MASKNET_PHASE1B_PROTOCOL.md)（训练前冻结，2026-11-27T12:43:23Z）
- 报告：[`docs/bench/MASKNET_PHASE1B_REPORT.md`](../../../docs/bench/MASKNET_PHASE1B_REPORT.md)
- 命令：见 `command.txt`；stdout 见 `runner.log`
- 日期：2026-11-27（UTC）
- 状态：**`PHASE1B_NEGATIVE_STOP`** / `PHASE1B_NEGATIVE_STOP_MASKNET_TRAINING_RESEARCH`

## 1. 运行摘要

| 项 | 值 |
|---|---|
| 阶段 11 封存 | `archive/phase01_evidence.tar.gz` SHA-256 `95e68d64…30eb8`；27/27 文件校验通过 |
| 阶段 11 目录 | 只读复用，未覆盖；运行后再次校验通过 |
| 变体 | 5 个 × 300 步；全部 300/300 完成、损失/梯度有限 |
| 扫描 | 81 点 × 4 条训练片段 × clean/GN20，47.889 s；3 个 clean 可行点 |
| 基线评测 | 40 条验证片段 × 10 候选 × 2 条件 = 800 条记录，172.124 s |
| 总耗时 | **1,649.983 s**（27.5 min），预算 3,600 s |
| 峰值 RSS | 2,356.9 MB |
| 环境 | CPU 4 threads，torch 2.10.0+cpu；无 GPU、无下载 |
| 冻结权重 | AudioSeal generator/detector、PerTh 训练前后 SHA-256 一致 |
| 优化器 | 仅路由器参数；与冻结参数无交集 |
| 测试集 / calibration | 未加载 / 未使用 |
| 决定 | **负结果**：无变体通过全部 S1–S6；停止本轮 MaskNet 训练研究 |

## 2. 核心结果

### 2.1 通道退化诊断（阶段 11）

| 量 | 初始化 | 最终 |
|---|---:|---:|
| 末层 P/A 检测梯度范数比 | 0.0644 | 0.0586 |
| AudioSeal / PerTh 对共享 trunk 的加权占比 | 83.9% / 5.6% | 94.6% / 0.26% |
| AudioSeal 对 `m_P` 的梯度范数 | 1.631 | 2.043 |
| PerTh 对 `m_P` 的梯度范数 | 0.0920 | 0.00676 |
| reg 对 `m_P` 的梯度占比 | 0.0115% | 0.0096% |
| `m_A` / `m_P` 均值 | 0.5023 / 0.5123 | 0.99997 / 0.000206 |

- **H2 成立**：AudioSeal 的检测梯度主导共享 trunk 和 P 通道。
- **H1 不成立**：reg 量级仅约 PerTh 检测的 0.2%，余弦接近 0。
- **H3 成立**：P 末层梯度 0.4728（0–20 步）→ 0.0207（40–60 步）→ 0.00509（末 20 步）；P 掩码 std 0.00129 → 0.00019。

### 2.2 固定系数扫描

- Parallel 参考：A 0.9999、bit 1.0、P 1.0、SNR 15.4267 dB。
- 可行下界：A ≥ 0.979906、P ≥ 0.98、bit ≥ 0.995、SNR ≥ 16.4267 dB。
- 3 个可行点：`(0.75,0.875)`、`(0.875,0.875)`、`(1.0,0.875)`；选中 **`(0.75,0.875)`**（A 0.9850 / P 0.9995 / SNR 16.65）。
- clean 网格 SNR vs P public r = **−0.928**；SNR vs A presence r = **−0.108**。
- 选点在验证 40 条 clean：A 0.9925、bit 1.0、P 0.9992、SNR 16.228、PESQ 4.262、STOI 0.9941；但它是常数掩码，且 GN20 下 A 0.3703 / P 0.6482 / bit 0.8547，低于 Parallel（0.5233 / 0.7466 / 0.9578）。

### 2.3 五变体（validation clean，40 条 / 4 位说话人）

| 变体 | A 均值 | P 均值 | A pres | P pub | SNR dB | 失败项 |
|---|---:|---:|---:|---:|---:|---|
| `control_300` | 0.99998 | 0.00010 | 0.99998 | 0.0243 | 27.71 | S2,S3,S4,S6 |
| **`det_norm`** | **0.94974** | **0.82879** | **0.99795** | **0.99194** | **17.41** | **S3 only** |
| `balance_p8` | 0.99991 | 1.00000 | 0.99928 | 0.99998 | 14.99 | S2,S3,S4 |
| `init_lr` | 0.99959 | 0.01352 | 0.99998 | 0.0288 | 27.71 | S2,S3,S4,S6 |
| `min_floor` | 0.99970 | 0.06120 | 0.99998 | 0.0513 | 27.35 | S3,S4,S6 |

`det_norm` 通过 S1/S2/S4/S5/S6，**仅 S3 失败**：A 均值 0.94974 > 0.90（P 均值 0.82879 在区间内，两通道 std 均 > 1e−3）。其六项 S4 下界全部通过：A −0.00288、P −0.01530、bit 0、SNR +2.18822 dB、PESQ +0.02415、STOI +0.00110。按预注册门槛，不能判为通过；未放宽 S3。

`control_300` 与 `init_lr` 仍为 A-only；`balance_p8` 两通道全开、等价 Parallel；`min_floor` 只把 P 抬到 0.0612，检测不足。

### 2.4 数据切分审查

20 train / 4 validation / 6 calibration 位说话人，200/40/60 条；10 位测试说话人封存；四向不相交。训练音频 **0.5416 h**，远低于论文 train-clean-100 约 251 位 / 100 h；未下载、未复用 calibration/test。Phase 2 数据条件不具备。

## 3. 文件

| 文件 / 目录 | 内容 |
|---|---|
| `archive/` | 阶段 11 证据 tar.gz、逐文件 SHA-256、冻结代码哈希 |
| `archive_verification.json` | 27 文件校验结果与 tarball 哈希 |
| `stage11_diagnostics/{init,final}.json` | 阶段 11 初始化/最终的逐项梯度、余弦、符号冲突、掩码统计 |
| `scan.json` / `scan.csv` | 81 点 × 2 条件的逐项记录与汇总，选点与可行界 |
| `baselines/` | 40 条 × 10 候选 × 2 条件评测记录与汇总 |
| `variants/<name>/` | 5 个变体的 `train_log.csv`（300 行）、`diagnostics_init/final.json`、`eval_records.json`（160 条）、`eval_summary.json`、`screening.json`、`result.json`、checkpoints |
| `screening.json` / `screening.md` | S1–S6 矩阵与最终决定 |
| `split_review.json` | 四向隔离、训练时长、论文规模对照 |
| `run_meta.json` | 状态、环境、冻结前后哈希、耗时、峰值 RSS、优化器审计 |
| `analysis_metrics.json` | 派生指标、H1–H3、扫描、变体 headline |
| `figures/` | 10 张图；`figures.json` 记录路径与 SHA-256 |
| `runner.log` / `command.txt` | 实际 stdout 与命令 |
| `checksums.sha256` | 本目录全部文件（不含自身） |

## 4. 校验

```bash
cd algorithms/a045
sha256sum -c evidence/bench/masknet_phase1b/archive/phase01_files.sha256
cd evidence/bench/masknet_phase1b
sha256sum -c checksums.sha256
```

## 5. 非声明

- 不声称这是作者官方 MaskNet，或复现了作者未公开的结构、权重、训练配方。
- 不声称论文数值、泛化、统计非劣效、TPR/FPR 或 14 条件结果。
- 单批：4 条训练片段、4 位验证说话人、40 条验证片段、300 步；不能写成训练收敛或自适应路由普遍有效。
- `det_norm` 是自设的检测损失归一化技巧；`min_floor` 是独立改进变体，不属于论文公式。
- 不把 `det_norm` 的“只差 S3”写成通过；不因负结果放宽 S3 或 S4。
- 本轮未启动 Phase 2/3、未下载数据、未租 GPU、未修改官方权重、未影响 A095、未提交 PR 或 push。