# A045 个人模块报告

**项目**：Multiplexing Neural Audio Watermarks with Adaptive Routing（arXiv:2511.02278 v3）课程复现  
**个人角色**：方法核验、CPU 适配、评测框架、正式实验、诊断、阈值迁移 pilot、GN20 确认实验与 MaskNet(A,P) 独立重实现 pilot  
**日期**：2026-11-27（最终交付版；初版 2026-11-22）  
**代码与证据**：`algorithms/a045`

> 本报告只陈述本项目真实执行并留有证据的工作。论文的 `MaskNet(A,P)` 权重未发布，`A_T` 是历史适配权重，`PA-TFM` 是独立实现，MaskNet 训练部分是**本项目独立重实现的 11,090 参数路由器**；因此本项目定位为“机制复现 + 缩小版基础实验 + 诊断与创新 pilot”，不是论文全量数值复现。浏览器人工验收尚未完成，本报告不声称已验收。最终交付索引见 `docs/DELIVERY.md`，接口见 `docs/INTERFACE.md`，创新评分证据见 `docs/INNOVATION_EVIDENCE.md`。

---

## 1. 摘要

本项目在仅有 CPU、不训练大模型、不修改作者原始权重的条件下，完成了以下工作：

1. **方法身份核验**：确认上游当前 HEAD 只发布 presence 包；历史 tag `v0.2.0-latent600` 只含 `MaskNet_AT_P`；论文的 `MaskNet(A,P)` 不可得；`PA_TFM` 必须标注为本项目独立实现。
2. **两项关键诊断**：定位 `A_T` “presence 正常、payload 近随机”的根因是适配 decoder 的消息条件化崩塌；定位 `PA_TFM` “高 SNR、低检测”的根因是默认掩码过度衰减。
3. **30 条正式基础实验**：10 位独立测试说话人 × 3 条 × 8 变体 × 6 条件 = 1,440 条记录，30/30 成功、0 失败，全部音频、逐样本记录、日志与校验和留存。
4. **阈值迁移 pilot**：按预注册协议完成 30 条校准片段、10 条测试正例、20 条测试负例的独立校准与测试，检验 H1–H4；只报告原始分数与探索性区间，不报告 1% FPR 工作点下的 TPR。
5. **GN20 阈值迁移确认**：在独立 30 正例/100 负例上冻结 pilot 阈值后复现 P/GN20 的 TPR 损失（30/30 → 19/30），并验证 GN20 条件校准恢复 TPR（30/30）伴随 FPR 上升（0/100 → 1/100）；低阈值用于 Clean 时 FPR 11/100。**不是无代价改进，不声称 TPR@1%FPR。**
6. **MaskNet(A,P) 独立重实现 pilot（负结果）**：按论文公式独立实现 11,090 参数 1D-CNN 路由器，冻结官方 A/P，完成 Phase 0 管线核验、Phase 1 单批 400 步训练与 Phase 1b 梯度诊断、81 点固定系数扫描和五种修复实验。Phase 1 路由器塌缩为 A-only（`m_P=0.000206`）；Phase 1b 的 `det_norm` 把 P public 从 0.0243 救回到 0.99194，S4/S5/S6 全过，但验证 A 均值 0.94974 超过预注册 S3 的 0.90 上限，**仍判负**。正式判定 `PHASE1B_NEGATIVE_STOP_MASKNET_TRAINING_RESEARCH`，未启动 Phase 2/3。
7. **工程交付**：五方法 CPU 推理服务与前端接入、可断点续跑的批量 runner、独立分析器、校验和体系、复现文档。

核心结论是：在本项目的模拟传输条件下，官方 A 与 P 的原始检测分数在 MP3、OPUS、重采样和 3.4 kHz 低通下基本不退化，**GN20 是唯一造成大幅退化的条件**；A 的音质代价明显低于 P；历史 A_T 不能用于 payload 结论，历史 MaskNet 不是论文 MaskNet，PA-TFM 默认配置检测失败。GN20 确认实验进一步表明，P 的退化主要来自绝对分数标定漂移而非排序失效；条件校准能恢复 TPR，但会付出 FPR 代价。MaskNet 独立重实现表明 A 检测梯度主导共享 trunk 与 P 通道，`det_norm` 能救回 P 通道但仍未通过冻结的 S3。所有负面结果均按原样保留。

---

## 2. 背景、边界与个人职责

### 2.1 论文与代码来源

- 论文：Yuan, Huang, Sun, Jin, Zhang. *Multiplexing Neural Audio Watermarks with Adaptive Routing*. arXiv:2511.02278 v3, SLT 2026。
- 作者仓库：`eer000/Multiplexing-Neural-Audio-Watermarks-with-Adaptive-Routing`，HEAD `640465b…`。
- 历史发布：tag `v0.2.0-latent600`，commit `cebe3e65262795be0e392a993b3eda501b0b4718`。
- 数据：LibriSpeech dev-clean（OpenSLR SLR12，CC BY 4.0）。

### 2.2 约束

| 约束 | 执行情况 |
|---|---|
| 不影响 A095 项目 | 全部依赖只装在 A045 独立 venv；未修改 A095 文件或环境 |
| 不训练大型模型 | 仅训练本项目 11,090 参数独立路由器 pilot（Phase 0/1/1b）；未训练任何官方 A/P 生成器或检测器 |
| 不修改作者原始权重 | 官方 AudioSeal/PerTh 权重只读，训练前后 SHA-256 一致；CPU 适配仅改设备与线程设置 |
| 不伪造检测性能或论文结果 | 原始分数、失败记录、负面结果全部保留；独立实现单独标注 |
| 不进行未经确认的高成本实验 | 先诊断、先 smoke、先 pilot；30 条正式实验在诊断完成后执行 |
| 不创建 PR | 未 push、未创建 PR、未做小组最终提交 |
| 不影响共享环境 | 未开公网端口；浏览器验收走本地/SSH 隧道；未购买资源 |

### 2.3 个人负责模块

1. CPU 环境重建与依赖审计（A045 venv）。
2. 方法身份核验与证据固化。
3. 五方法推理服务、错误处理与前端联调（真实 AudioSeal 路径）。
4. 基准数据清单、30 条测试集与 30 位说话人校准池。
5. 统一评分、攻击、质量指标与可断点续跑 runner。
6. A_T payload 与 PA-TFM 诊断实验。
7. formal30 正式实验、统计分析与可视化。
8. 阈值迁移 pilot 的设计落地、采集、拟合与分析。
9. GN20 阈值迁移确认实验与 MaskNet(A,P) 独立重实现 pilot（Phase 0/1/1b）。
10. 报告、README、实验指南与证据校验。

---

## 3. 方法身份核验

身份核验先于所有性能结论。完整证据见 `docs/bench/METHOD_IDENTITY.md` 与 `evidence/bench/method_identity.json`。

| 平台方法 | 本项目变体 | 真实身份 | 可声称 | 不可声称 |
|---|---|---|---|---|
| `audio_seal` | `A_T`（Web）/ `A`（离线基准） | Web 为历史发布 step-600 **适配**生成器/检测器；离线基准 `A` 为官方基座 | Web 仅称适配 AudioSeal（A_T）；离线 `A` 可称官方 AudioSeal | 把 Web 的 A_T 结果当作官方 A 复现 |
| `perth` | `P` | PerTh 生成器 + decoder confidence | proxy 检测分数 | 独立第三方检测器 |
| `parallel_ap` | `Parallel_A_P` | `x + δ_A + δ_P` | 直接并联基线/系统级 OR | 论文 MaskNet 路由 |
| `masknet_at_p` | `MaskNet_AT_P` | 历史 `v0.2.0-latent600` 路由 | 历史权重诊断 | 论文 `MaskNet(A,P)` |
| `patfm` | `PA_TFM` | 本项目 Eq.4 独立实现，自选常数 | 独立实现诊断 | 论文 PA-TFM 数值 |

**Web 与离线基准的差异**：`audio_seal` 页面加载 `weights/generator.pt` / `weights/detector.pt`（step-600 适配权重，A_T），不是官方基座 A；formal30 中的 `A` 使用官方基座、`A_T` 使用适配权重，两者分开报告。2026-11-27 已修正页面文案、服务 `caliber` 口径与 README/PROGRESS，避免把 A_T 写成官方 A 复现。详见 `docs/METHOD_DISPLAY_AUDIT.md` 与 `docs/bench/METHOD_IDENTITY.md` §4.2。

诊断分支：`A_T`（step-600 适配权重，presence-only）、`Parallel_AT_P`（A_T + P 诊断）。

本项目另有一个**不在平台五方法中**的独立 `MaskNet(A,P)` 路由器（11,090 参数，随机初始化 seed 123，未加载历史 `masknet.pt`），只用于第 6c 节的训练研究；它既不是作者官方 MaskNet，也不是平台上的 `masknet_at_p` 历史权重。

核验要点：

- 上游 HEAD 没有 `MaskNet(A,P)` 推理路径，也没有对应权重；`train_mask.py` 是占位实现。
- 历史 release 的 `MaskNet_AT_P` 输入是 A_T 与 P，不是论文的 A 与 P；实测掩码接近 1，路由接近恒等。
- A_T 的 encoder 与官方 A 相同，差异集中在 decoder 的消息条件化路径；因此 A_T 的 presence 不能替代 payload 结论。
- P 的检测分数来自 PerTh decoder confidence，不是独立训练的检测器；系统级 OR 只能作为 proxy。

---

## 4. 诊断工作

### 4.1 A_T：presence 正常、payload 随机

**现象**：A_T 的 presence 在 clean 与全部攻击条件下稳定在 0.943–0.954，但 16 bit payload 的“位窗全对”为 **0/180**，平均位准确率仅 0.508–0.552，处于随机水平。

**定位过程**：固定同一音频与消息，逐组件互换官方 A 与 A_T 的 encoder / msg_processor / decoder，做位级对比。

| 组件 | 观察 |
|---|---|
| encoder | 与官方 A 相同（权重与输出一致） |
| msg_processor | 相对差约 0.73%，不足以解释位错误 |
| decoder | 相对差约 6.48%；在相同音频上官方 decoder 位准确率接近 1，A_T decoder 接近 0.5 |
| 历史训练日志 | 未发现位丢失或训练中断 |

**结论**：A_T 的失败来自适配 decoder 的消息条件化崩塌，不是采样率、位序、标签或攻击造成。A_T 只能作为 presence 诊断分支，不能用于 payload 或完整水印复现。证据：`docs/bench/AT_PAYLOAD_DIAGNOSIS.md`。

### 4.2 PA-TFM：高 SNR、低检测

**现象**：默认配置下 SNR 34.72 dB、PESQ 4.642，听感几乎无损伤；但 A 通道原始分数仅 0.008–0.013，P 通道 0.011–0.059，主分数 0.016–0.044，30 条在所有条件下均无 presence ≥0.5。

**定位过程**：检查 Eq.4 实现的掩码统计与信号路径。

| 指标 | 实测 |
|---|---:|
| 掩码均值 A | 0.1126 |
| 掩码均值 P | 0.0406 |
| 掩码和均值 | 0.1532 |
| 逐片段掩码最大值 A | 0.417–0.465 |
| 逐片段掩码最大值 P | 0.163–0.233 |
| 检测 ≥0.5 | 0/30 × 6 条件 |

**结论**：默认常数下的掩码对两路残差过度衰减，水印能量不足以被检测器识别。高 SNR 是“水印被压掉”的结果，不是方法优势。该实现是独立实现，不能与论文 PA-TFM 数值对比；调参变体也不能称为论文复现。证据：`docs/bench/PATFM_DIAGNOSIS.md`。

### 4.3 MaskNet_AT_P：历史路由接近恒等

| 指标 | 实测 |
|---|---:|
| 掩码均值 A / P | 0.9980 / 1.0000 |
| 路由输出 − Parallel_AT_P 残差功率（NA） | -68.5 dB |
| 同一残差功率（OPUS） | -7.4 dB |
| 质量差 vs Parallel_AT_P | ΔSNR +0.001 dB，ΔPESQ +0.002 |
| 主分数差 | 0.000 |

**结论**：历史权重在当前输入上饱和到 1，输出几乎等同直接相加，不能作为论文 MaskNet 的复现或消融证据。证据：`evidence/bench/formal30_analysis/figures/masknet_saturation.png`。

---

## 5. 30 条正式基础实验

### 5.1 设计

| 项 | 值 |
|---|---|
| 数据 | LibriSpeech dev-clean；10 位独立测试说话人 × 3 条 = 30 条 |
| 时长 | 6.02–11.93 s，均值 8.42 s，总计 252.66 s |
| 变体 | `clean`、`A`、`A_T`、`P`、`Parallel_A_P`、`Parallel_AT_P`、`PA_TFM`、`MaskNet_AT_P` |
| 条件 | `NA`、`MP3`、`OPUS`、`GN20`、`RS8`、`LP3400` |
| 消息 | `1010000001000101`（16 bit） |
| 记录 | 1,440 条；30/30 样本成功，0 失败 |
| 运行 | 1,269.09 s（4 threads），单样本均值 42.18 s |
| 校验 | 1,504 项 SHA256 全部通过 |
| 配置签名 | `6bf2381ac5cfc388946a71d3ead6401fcfa8c1919c4938d1a29dd6d9e023b7d5` |

runner 支持断点续跑：同一 `--out` 重跑跳过已完成样本，配置签名不一致时拒绝混写。逐样本保存 `record.json`、`metrics.csv` 与 48 个 WAV；分析写入独立目录，避免污染原始 run 的校验和。

### 5.2 质量

clean（NA）下：

| 方法 | SNR dB | PESQ-WB | STOI |
|---|---:|---:|---:|
| A | 27.00 ± 3.30 | 4.458 ± 0.050 | 0.9986 ± 0.0008 |
| P | 15.64 ± 0.81 | 4.395 ± 0.078 | 0.9933 ± 0.0015 |
| Parallel_A_P | 15.28 ± 0.72 | 4.312 ± 0.092 | 0.9920 ± 0.0017 |
| A_T | 29.12 ± 1.77 | 4.012 ± 0.271 | 0.9962 ± 0.0024 |
| PA_TFM | 34.72 ± 0.79 | 4.642 ± 0.002 | 0.9999 ± 0.0000 |

配对差（同一片段，说话人聚类 95% CI）：

- A − P：ΔSNR **+11.360 dB** [+9.609, +12.937]，ΔPESQ +0.063 [+0.035, +0.090]；
- Parallel − A：ΔSNR **-11.720 dB** [-13.181, -10.130]，ΔPESQ -0.145 [-0.173, -0.116]；
- Parallel − P：ΔSNR -0.360 dB，说明并联的额外质量代价主要来自 P 通道；
- A − A_T：ΔSNR -2.124 dB，但 ΔPESQ **+0.446**，说明 SNR 与感知质量不单调；
- PA_TFM − Parallel：ΔSNR +19.438 dB，但这是掩码过衰减的结果，不能作为质量优势。

### 5.3 检测（原始分数，无阈值）

主分数均值：

| 方法 | NA | MP3 | OPUS | GN20 | RS8 | LP3400 |
|---|---:|---:|---:|---:|---:|---:|
| A | 1.000 | 1.000 | 1.000 | **0.499** | 1.000 | 0.999 |
| P | 0.999 | 0.998 | 0.996 | **0.644** | 0.999 | 0.999 |
| Parallel_A_P | 1.000 | 1.000 | 1.000 | **0.663** | 1.000 | 0.999 |
| A_T | 0.953 | 0.953 | 0.953 | 0.943 | 0.954 | 0.954 |
| PA_TFM | 0.039 | 0.044 | 0.026 | 0.016 | 0.039 | 0.040 |

描述性计数（presence ≥0.5，**不是 TPR**）：

- A：GN20 14/30，其余条件 30/30；
- P：GN20 23/30，其余条件 30/30；
- Parallel_A_P：GN20 23/30，其余条件 30/30；
- A_T：全部条件 30/30（presence-only）；
- PA_TFM：全部条件 0/30。

payload：A 的“位窗全对”为 170/180（GN20 20/30，其余 30/30）；A_T 为 0/180。

**解读**：MP3、OPUS、RS8、LP3400 对 A/P/Parallel 的原始分数影响接近零；GN20 是唯一大幅退化条件。P 在 GN20 下的退化小于 A，但 OR 相对 P 的增益有限，说明两通道在噪声下退化相关，不能把 OR 当成独立证据的简单叠加。LP3400 使 A 的端到端 SNR 相对 NA 下降 17.23 dB，但检测分数几乎不变，说明“水印被滤除”与“检测失败”不是同一件事，必须同时报告相对 attacked clean 的质量。

### 5.4 统计与可复现性

- 质量与检测均报告片段级 mean ± SD；
- 推断区间使用 10 位说话人的 cluster bootstrap，不以片段为独立样本；
- 不选阈值、不扫阈值、不报告 TPR/FPR；0.5 只是描述性参考点；
- 30 条正例不足以支撑 1% FPR 工作点下的 TPR，clean 的 0/30 也不能证明 FPR≤1%；
- 全部负面结果（GN20 退化、A_T payload 失败、PA-TFM 检测失败、MaskNet 近恒等）原样保留。

完整结果与图见 `docs/bench/FORMAL30_REPORT.md` 和 `evidence/bench/formal30_analysis/`。

---

## 6. 阈值迁移创新 pilot

**设计（预注册）**：

- 校准集：30 位不同说话人的 30 条片段，每条生成 1 条负样本 + A/A_T/P/Parallel_A_P 四方法正样本，6 条件；
- 测试集：10 条正例、20 条负例，来自独立的 10 位测试说话人（负例每人 2 条）；
- 阈值只在校准集拟合，测试集只评估；
- 固定 clean 阈值 vs 条件 oracle；H1–H4 方向性检验；
- α=0.01，但 n=30 校准负样本下保守 CP 阈值不可行（0 FP 的 95% 上界约 9.5%），因此只报告经验阈值与探索性区间；
- 不报告 1% FPR 下的 TPR；20 条测试负例无法分辨 1% FPR。

**执行**：1,260 条记录（900 校准 + 240 测试正 + 120 测试负），60 个片段，采集 770.5 s；阈值仅用校准说话人；测试只评一次；两个目录的 SHA256 全部通过。

**结果**：

| 项 | 观察 |
|---|---|
| 固定 clean 阈值 | A 0.031569、A_T 0.911582、P 0.645346、Parallel OR 0.031569/0.645346；校准 TPR 均 30/30、FPR 0/30 |
| 保守 CP | 四个方法均不可行（0/30 的 CP 上界 0.0950 > 0.01） |
| H1 FPR 漂移 | **未触发**；A/P/Parallel 测试 FPR 均 0/20；A_T OPUS 1/20、LP3400 2/20，但聚类下界为 0 |
| H2 TPR 损失 | **触发（仅 P/GN20）**：固定阈值 TPR 0.600（6/10），oracle 1.000（10/10），GN20 oracle 阈值 0.088663 vs clean 0.645346 |
| H3 负样本上移 | **名义触发（仅 A_T/OPUS）**：KS 0.350、均值 +0.0337、p90 -0.0092，方向混合；A_T payload 已失效；检验未做多重比较校正 |
| H4 通道异质性 | **未触发**：最大 KS 差 0.15、均值位移差 0.0425；GN20 下 A/P 都下移 |

**关键限制**：

- A 的固定阈值 0.0316 只是 30 条 clean 校准负样本最大值之上，**不是 0.5 工作点，也不是 1% FPR 阈值**；A 的 TPR 全为 10/10 不能说明其阈值迁移问题不存在。
- Parallel OR 的 TPR 全为 1.000 是因为 A 分支的宽松阈值主导；不能声称 OR 在真实工作点下鲁棒。
- P 的 H2 信号是 proxy（decoder confidence）上的方向性结果，10 条测试正例的 TPR 区间为 [0.313, 0.832]；条件 oracle 需要已知条件，不是可部署策略。
- 本 pilot 不启动 Phase 1 扩大实验；是否扩大由用户确认。

完整报告：`docs/bench/THRESHOLD_TRANSFER_PILOT.md`；证据：`evidence/bench/calibration_pilot/` 与 `calibration_pilot_analysis/`。

---

## 6b. GN20 阈值迁移确认实验

Pilot 只在 10 条正例/20 条负例上观察到 P/GN20 的方向性信号。确认实验复用独立测试集，先冻结阈值，再评分一次，回答四个问题：问题是否复现、条件校准能恢复多少 TPR、FPR 代价是什么、低阈值能否无条件复用。

**设计**：

- 校准：30 条片段（30 位校准说话人），只拟合阈值；
- 测试：30 条正例（10 位测试说话人 ×3）、100 条负例（同一 10 位测试说话人 ×10）；
- 方法：P（主）、Parallel_A_P（次级对照）；条件：Clean、GN20；
- 阈值：P Clean 0.6453455090522767 / GN20 0.08866347372531892，逐位复现 pilot 并冻结；`test_used_for_fit=false`；
- 数据分离：测试与校准说话人、话语 ID、源音频 SHA-256 均无交集；Pilot 10 正/20 负已见样本未参与拟合，另报未见 20/80 子集。

**结果（PerTh P）**：

| 场景 | TPR | FPR | Wilson 95% TPR | Wilson 95% FPR |
|---|---:|---:|---|---|
| C1 Clean 固定 → Clean | 30/30 = 1.000 | 0/100 | [0.886, 1.000] | [0.000, 0.037] |
| C2 Clean 固定 → GN20 | 19/30 = 0.633 | 0/100 | [0.455, 0.781] | [0.000, 0.037] |
| C3 GN20 校准 → GN20 | 30/30 = 1.000 | 1/100 = 0.010 | [0.886, 1.000] | [0.002, 0.054] |
| C4 GN20 校准 → Clean | 30/30 = 1.000 | 11/100 = 0.110 | [0.886, 1.000] | [0.063, 0.186] |

- 配对差 C3−C2：**ΔTPR +0.367** [0.167, 0.567]；**ΔFPR +0.010** [0.000, 0.030]。
- Pilot 未见子集（20 正/80 负）：C2 14/20 = 0.700、C3 20/20 = 1.000，FPR 均 0/80。
- GN20 AUC 0.9997（仅 1 次逆序）；正例均值 0.999 → 0.644，负例均值 0.031 → 0.005；排序几乎不变，退化来自绝对分数标定。
- 最低通过正例 0.090654 仅高于阈值 0.00199；唯一 FP 0.091968 比该正例还高 0.00131；C3 的 30/30 余量极窄。
- Parallel 对照：C2 30/30、FPR 0/100；C3 30/30、FPR 6/100（ΔFPR +0.060 [0.020, 0.110]）；A 分支低阈值主导 OR，无 TPR 收益但有 FPR 代价。

**四项加分维度**：

1. **发现问题**：Pilot 中只有 P/GN20 触发 TPR 损失；clean 阈值 0.645 与 GN20 条件阈值 0.0887 相差 7 倍，固定阈值在噪声下可能整体失配。
2. **验证问题**：独立 30/100 测试、冻结阈值后，C2 复现 19/30 = 0.633 的 TPR 损失；C3 恢复 30/30；C4 反向使用导致 11/100 FPR。数据泄漏审计全部通过。
3. **分析原因**：GN20 下 P 的正负分数同时下移，AUC 仍为 0.9997；问题不是排序失效，而是 clean 阈值落在 GN20 正例分布内部。阈值按校准负例最大值 +1 ulp 设置，校准 0 FP 没有安全余量；测试负例尾部超过校准范围时出现 1 个 FP。
4. **提出并验证改进**：使用同条件独立校准并冻结阈值，可把 TPR 从 19/30 提升到 30/30，但 FPR 从 0/100 升到 1/100；同一低阈值用于 Clean 时 FPR 11/100。改进依赖条件信息，且不是无代价；没有可靠条件估计器时应使用 Clean 阈值并接受 GN20 的 TPR 损失。

**限制**：30 条校准负例 0 FP 的 CP 上界 0.0950，100 条测试负例 0 FP 的上界约 0.0295；C3 的 FPR Wilson 上界 0.054。**不能声称 TPR@1%FPR。** P 是 decoder confidence proxy；单一 GN20 噪声实现；10 位测试说话人；不评估 payload/音质。

完整报告：`docs/bench/GN20_CONFIRMATION_REPORT.md`；证据：`evidence/bench/gn20_confirmation/`。

---

## 6c. MaskNet(A,P) 独立重实现与负结果

**身份边界**：论文的 `MaskNet(A,P)` 权重与训练配方未公开。本节的路由器是本项目按论文公式与公开描述独立实现的 1D-CNN（`Conv1d(1→24,9)→ReLU→…→Conv1d(24→2,9)→sigmoid`，11,090 参数，seed 123），**不是作者官方 MaskNet**，也不加载历史 `masknet.pt`（那是 `MaskNet_AT_P`）。训练只更新该路由器；官方 AudioSeal 生成器/检测器与 PerTh 全部冻结，训练前后权重 SHA-256 一致。完整研究章节见 `docs/bench/MASKNET_RESEARCH_CHAPTER.md`。

**Phase 0/1（单批筛选）**：Phase 0 验证管线与冻结纪律：PerTh 内部/公开分数平均差 `3.64e−5`、Pearson `0.99999998`；A/P 末层通道梯度 1.297/0.149；优化器只含路由器参数。Phase 1 在单批 4 条 4 s 片段上训练 400 步（训练 321.6 s、评测 201.4 s）：损失 6.936→3.804，其中 A BCE 贡献 **97.6%**，PerTh 项反从 0.884 变差到 0.988；第 39 步 `m_A>0.99`、第 48 步 `m_P<0.01`；最终 `m_A=0.99997`、`m_P=0.000206`，P public 配对下界 **−0.9953**（要求 ≥−0.02），仅达 Level 0。

**Phase 1b（冻结协议下的梯度诊断与修复）**：

| 变体 | 设计 | 验证 A 均值 | 验证 P 均值 | clean A pres | clean P pub | clean SNR | 失败项 |
|---|---|---:|---:|---:|---:|---:|---|
| `control_300` | 论文公式重实现，300 步对照 | 0.99998 | 0.00010 | 0.99998 | 0.0243 | 27.71 | S2,S3,S4,S6 |
| **`det_norm`** | L_A/L_P 除以冻结常数 5.4533 / 0.8838 | **0.94974** | **0.82879** | **0.99795** | **0.99194** | **17.41** | **S3 only** |
| `balance_p8` | λP=8 | 0.99991 | 1.00000 | 0.99928 | 0.99998 | 14.99 | S2,S3,S4 |
| `init_lr` | 末层权重 ×0.25、bias=logit(0.75/0.875)、lr 5e−4→5e−5 | 0.99959 | 0.01352 | 0.99998 | 0.0288 | 27.71 | S2,S3,S4,S6 |
| `min_floor` | 0.10 通道均值下限惩罚（独立改进，非论文公式） | 0.99970 | 0.06120 | 0.99998 | 0.0513 | 27.35 | S3,S4,S6 |

**梯度证据**：

- **H2 成立**：AudioSeal 对共享 trunk 的加权占比 83.9%→94.6%，PerTh 5.6%→0.26%；AudioSeal 对 `m_P` 的梯度 1.631→2.043，PerTh 0.0920→0.00676；A/P 对 `m_P` 的梯度倍数 17.7×→302×。
- **H3 成立**：`control_300` 末层 P 梯度均值 0.4728（0–20 步）→0.0207（40–60 步）→0.00509（末 20 步）；P 掩码 std 0.00129→0.00019。
- **H1 不成立**：reg 在 `m_P` 各损失梯度中占比约 0.0115%，余弦 −0.0136，符号冲突率 51.6%。

**固定系数扫描**：81 点中 clean 仅 3 个可行点，选中 `(0.75,0.875)`（A 0.9850 / P 0.9995 / SNR 16.65 dB）；但它是**常数掩码，不是自适应路由**，GN20 下 A 0.3703 / P 0.6482 低于 Parallel 的 0.5233 / 0.7466。

**`det_norm` 的部分改善与未通过原因**：把 A/P 检测损失按冻结预训练常数归一化后，P public 从 0.0243 提升到 **0.99194**；S4 六项说话人聚类下界全部通过（最紧为 P public **−0.01530**，门槛 −0.02）；S5 末层梯度 0.4245/0.3951；S6 差值 **0.96765**。但按预注册 S3，验证 A 均值 **0.94974 > 0.90**（P 0.82879 在 `[0.10,0.90]` 内，std 0.0482/0.1566 均 >1e−3），因此**未通过单批筛选**。没有放宽 S3/S4，也没有把“仅差 S3”写成通过。

**正式判定**：五个变体均未通过全部 S1–S6，按训练前冻结规则判定 **`PHASE1B_NEGATIVE_STOP_MASKNET_TRAINING_RESEARCH`**，停止本轮训练研究，未启动 Phase 2/3。Phase 2 数据条件也不具备：本项目训练音频 0.5416 h，论文约 100 h。该负结果只说明本项目在当前损失权重、单批 4 条数据与初始化下的独立重实现未通过预注册筛选，不是对论文路由器设计的证伪。

**不可声称**：不得称为作者官方 MaskNet，不得声称“自适应路由有效”或“论文 MaskNet 已复现”，不得把 `det_norm` 写成通过，不得把固定扫描点当作学习路由。

完整报告：`docs/bench/MASKNET_PHASE1B_REPORT.md`；研究章节：`docs/bench/MASKNET_RESEARCH_CHAPTER.md`；证据：`evidence/bench/masknet_phase01/` 与 `evidence/bench/masknet_phase1b/`。

---

## 7. 工程与可复现性

### 7.1 五方法服务

- `backend/app.py`：FastAPI 服务，支持五方法上传、参数、真实推理、WAV/JSON 下载与结构化错误；
- `backend/pipeline.py`：A / P / Parallel / MaskNet_AT_P / PA_TFM 统一管线；**不包含**第 6c 节的独立路由器（后者只用于离线研究）；
- 完整接口契约见 `docs/INTERFACE.md`；
- 前端通过课程平台页面接入；真实 AudioSeal 临时上传已验证（SNR 29.1624 dB、A 0.963677、2.8092 s）；
- 演示样例是项目合成信号，页面与 `provenance.json` 明示，不冒充真人语音；
- 浏览器逐项人工验收尚未完成，见 `BROWSER_ACCEPTANCE.md`。

### 7.2 评测脚本

| 脚本 | 作用 |
|---|---|
| `scripts/bench/common.py` | 模型加载、残差生成、统一评分、攻击与质量指标 |
| `scripts/bench/run_smoke.py` | 小规模 smoke，验证管线 |
| `scripts/bench/run_formal.py` | 30 条正式 run，可断点续跑，逐样本落盘 |
| `scripts/bench/analyze_formal.py` | 质量/检测/鲁棒性/配对差/图 |
| `scripts/bench/diagnose_at_payload.py` | A_T 组件互换与位级诊断 |
| `scripts/bench/diagnose_patfm.py` | PA-TFM 掩码与检测诊断 |
| `scripts/bench/run_calibration.py` | 阈值迁移 collect/fit |
| `scripts/bench/analyze_calibration_pilot.py` | pilot 表、图与 H1–H4 |
| `scripts/bench/run_gn20_confirmation.py` | GN20 确认：审计、冻结、评分、分析 |
| `scripts/bench/train_masknet_phase01.py` | MaskNet 独立重实现 Phase 0 检查 + Phase 1 单批 400 步 |
| `scripts/bench/analyze_masknet_phase01.py` | Phase 1 验证评测与等价边界 |
| `scripts/bench/run_masknet_phase1b.py` | Phase 1b 梯度诊断、81 点扫描、五变体训练与筛选 |
| `scripts/bench/analyze_masknet_phase1b.py` | Phase 1b 汇总、图表与 S1–S6 判定 |

### 7.3 证据与校验

- 每个 run 有独立 `checksums.sha256`；
- 分析产物单独目录、单独校验；
- 全局清单 `evidence/bench/checksums.sha256` 覆盖数据清单、脚本、文档与各 run 的校验文件；
- 阶段 11 与 Phase 1b 另有封存包 `evidence/bench/masknet_phase1b/archive/phase01_evidence.tar.gz`（SHA-256 `95e68d64…f6f30eb8`）与最终封存目录 `evidence/bench/masknet_final_seal/`；
- 失败记录不删除；配置签名不一致拒绝续写。

### 7.4 环境

A045 独立 venv：Python 3.10.12、torch 2.10.0+cpu、torchaudio 2.10.0+cpu、soundfile 0.12.1、numpy 1.26.4、scipy 1.15.3、pesq 0.0.4、pystoi 0.4.1、matplotlib 3.10.9。CPU 8 vCPU，无 GPU；未修改 A095 环境。

---

## 8. 限制与未完成事项

1. **不是论文全量复现**：数据、攻击配置、系统数量均缩小；所有数值只对本项目协议负责。
2. **MaskNet(A,P) 不可得**：论文路由权重未发布，历史 `MaskNet_AT_P` 不能替代。
3. **A_T payload 失效**：A_T 仅 presence 诊断，不能用于 payload 或完整水印结论。
4. **P 不是独立检测器**：P 是 PerTh decoder confidence；OR 是 proxy。
5. **PA-TFM 是独立实现**：默认检测失败，不得与论文数值对比。
6. **无 1% FPR 结论**：正式实验不报告 TPR/FPR；pilot 与 GN20 确认实验均不报告 1% FPR 工作点下的 TPR。确认实验的 30 条校准负例 CP 上界 0.0950、100 条测试负例 0 FP 上界约 0.0295，不足以认证 1% FPR。
7. **攻击是模拟传输**：MP3/Opus 使用库默认参数，不是真实链路或论文配置。
8. **浏览器验收未完成**：需要用户逐项确认上传、参数、下载、试听与失败提示；步骤见 `BROWSER_ACCEPTANCE.md`。
9. **MaskNet 负结果不能外推**：独立路由器只在单批 4 条 4 s 片段上训练、4 位验证说话人上筛选；`det_norm` 仅差 S3，但没有通过，不能声称自适应路由有效、泛化成立或论文 MaskNet 已复现；Phase 2 未启动。
10. **Phase 2 数据条件不具备**：本项目可用训练音频 0.5416 h，论文约 100 h，相差约两个数量级；未下载数据集、未复用 calibration/test。
11. **未做主观听测**：PESQ/STOI 是客观指标。
12. **演示音频为合成信号**：已在页面与 provenance 明示，未替换为真人语音。
13. **未 push、未创建 PR、未做小组最终提交**。

---

## 9. 复现与证据索引

```bash
cd algorithms/a045

# 环境检查
./.venv/bin/python -c "import torch, torchaudio, soundfile, pesq, pystoi; print(torch.__version__)"

# 正式实验（可断点续跑）
./.venv/bin/python scripts/bench/run_formal.py \
  --out evidence/bench/formal30 --threads 4
./.venv/bin/python scripts/bench/analyze_formal.py \
  --run evidence/bench/formal30 \
  --out evidence/bench/formal30_analysis

# 阈值迁移 pilot
./.venv/bin/python scripts/bench/run_calibration.py collect \
  --out evidence/bench/calibration_pilot \
  --methods A A_T P Parallel_A_P \
  --conditions NA MP3 OPUS GN20 RS8 LP3400 \
  --cal-limit 30 --test-pos-limit 10 --test-neg-limit 20 --threads 4
./.venv/bin/python scripts/bench/run_calibration.py fit \
  --out evidence/bench/calibration_pilot \
  --methods A A_T P Parallel_A_P \
  --conditions NA MP3 OPUS GN20 RS8 LP3400 \
  --alpha 0.01 --bootstrap 2000
./.venv/bin/python scripts/bench/analyze_calibration_pilot.py \
  --run evidence/bench/calibration_pilot \
  --out evidence/bench/calibration_pilot_analysis

# GN20 确认实验
./.venv/bin/python scripts/bench/run_gn20_confirmation.py audit
./.venv/bin/python scripts/bench/run_gn20_confirmation.py fit
./.venv/bin/python scripts/bench/run_gn20_confirmation.py evaluate --include-parallel
./.venv/bin/python scripts/bench/run_gn20_confirmation.py analyze --include-parallel

# MaskNet 独立重实现 Phase 0/1 与 Phase 1b（重跑写到新目录，不覆盖历史证据）
./.venv/bin/python scripts/bench/train_masknet_phase01.py \
  --outdir evidence/bench/masknet_phase01_rerun
./.venv/bin/python scripts/bench/analyze_masknet_phase01.py \
  --rundir evidence/bench/masknet_phase01_rerun
./.venv/bin/python scripts/bench/run_masknet_phase1b.py \
  --outdir evidence/bench/masknet_phase1b_rerun
./.venv/bin/python scripts/bench/analyze_masknet_phase1b.py \
  --rundir evidence/bench/masknet_phase1b_rerun

# 校验（只读）
cd evidence/bench/formal30 && sha256sum -c checksums.sha256
cd ../formal30_analysis && sha256sum -c checksums.sha256
cd ../gn20_confirmation && sha256sum -c checksums.sha256
cd ../masknet_phase01 && sha256sum -c checksums.sha256
cd ../masknet_phase1b && sha256sum -c checksums.sha256
cd ../masknet_final_seal && sha256sum -c checksums.sha256
```

主要文档：

- `README.md`：项目总览与边界；
- `docs/bench/FORMAL30_REPORT.md`：30 条正式实验报告；
- `docs/bench/EXPERIMENT_GUIDE.md`：数据、协议、评分与复现；
- `docs/bench/METHOD_IDENTITY.md`：方法身份；
- `docs/bench/AT_PAYLOAD_DIAGNOSIS.md`：A_T 诊断；
- `docs/bench/PATFM_DIAGNOSIS.md`：PA-TFM 诊断；
- `docs/bench/THRESHOLD_TRANSFER_DESIGN.md`：阈值迁移预注册；
- `docs/bench/THRESHOLD_TRANSFER_PILOT.md`：pilot 报告；
- `docs/bench/GN20_CONFIRMATION_DESIGN.md`：GN20 确认预注册；
- `docs/bench/GN20_CONFIRMATION_REPORT.md`：GN20 确认报告（四项加分维度）；
- `docs/bench/MASKNET_PHASE01_PROTOCOL.md` / `MASKNET_PHASE01_REPORT.md`：MaskNet Phase 0/1 协议与报告；
- `docs/bench/MASKNET_PHASE1B_PROTOCOL.md` / `MASKNET_PHASE1B_REPORT.md`：Phase 1b 冻结协议与报告；
- `docs/bench/MASKNET_RESEARCH_CHAPTER.md`：独立研究章节（梯度失衡、通道塌缩、扫描、五种修复、`det_norm` 分析）；
- `docs/DELIVERY.md`：最终交付索引与队友集成清单；
- `docs/INTERFACE.md`：五方法服务接口契约；
- `docs/INNOVATION_EVIDENCE.md`：创新评分证据表；
- `docs/METHOD_DISPLAY_AUDIT.md`：网页方法身份与文案审计。

主要证据：

- `evidence/bench/formal30/`：1,440 条记录与音频；
- `evidence/bench/formal30_analysis/`：表、图、`summary.json`；
- `evidence/bench/calibration_pilot/`：pilot 原始记录与阈值；
- `evidence/bench/calibration_pilot_analysis/`：pilot 表、图与假设检验；
- `evidence/bench/gn20_confirmation/`：确认实验审计、冻结阈值、520 条记录、指标、案例、图与校验和；
- `evidence/bench/masknet_phase01/`：Phase 0/1 检查、400 步训练、评测、checkpoint 与图；
- `evidence/bench/masknet_phase1b/`：梯度诊断、扫描、五变体、筛选与图；
- `evidence/bench/masknet_final_seal/`：阶段 11 + Phase 1b 最终封存包与清单；
- `evidence/bench/method_identity.json`：身份核验证据。

---

## 10. 创新成果评分证据（摘要）

逐项证据路径、核验命令与“可声称/不可声称”见 `docs/INNOVATION_EVIDENCE.md`。

| 维度 | 证据 | 结论口径 |
|---|---|---|
| 基础完成度 | 方法身份核验；30 条 × 8 变体 × 6 条件 = 1,440 条；五方法服务；质量/检测/鲁棒性；全套校验和 | 完成“机制复现 + 缩小版基础实验”，非论文数值复现 |
| 发现问题 | A_T payload 位窗全对 0/180；PA-TFM 全条件检测 0/30；MaskNet 历史路由近恒等 | 三个诊断分支均保留失败记录 |
| 验证问题 | 阈值迁移 pilot（30 校准 + 10 正 + 20 负）；GN20 确认（30 正 + 100 负，阈值冻结） | C2 复现 19/30 TPR，C3 恢复 30/30 但 FPR 1/100 |
| 分析原因 | A_T decoder 消息条件化崩塌；PA-TFM 掩码均值 0.1126/0.0406；GN20 AUC 0.9997；MaskNet H2/H3 | 原因分析均有对应证据文件 |
| 提出并验证改进 | GN20 条件校准恢复 TPR 但付 FPR 代价；MaskNet `det_norm` 部分改善 | 明确写“不是无代价改进”；`det_norm` 判负 |
| 工程与可复现性 | 断点续跑 runner、说话人聚类 bootstrap、只读校验和、最终封存包 | 命令可重跑，历史结果不被覆盖 |

不可声称：论文全量数值复现、论文 MaskNet 已复现、自适应路由有效、TPR@1%FPR、无条件无代价改进。

---

## 11. 引用

- Panayotov, Chen, Povey, Khudanpur. *LibriSpeech: An ASR corpus based on public domain audio books*. ICASSP 2015.
- Defossez et al. *AudioSeal: Proactive Detection of Voice Cloning with Localized Watermarking*. ICML 2024.
- Yuan, Huang, Sun, Jin, Zhang. *Multiplexing Neural Audio Watermarks with Adaptive Routing*. arXiv:2511.02278 v3, SLT 2026.