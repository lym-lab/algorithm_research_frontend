# A045 方法身份核验记录

- 核验时间：2026-11-21（UTC）
- 核验对象：arXiv 2511.02278v3、作者 GitHub 仓库、本仓库权重、PerTh 包、本项目 PA-TFM 实现
- 机器可读证据：`evidence/bench/method_identity.json`
- 核验脚本：`scripts/bench/verify_method_identity.py`
- 结论适用范围：只描述**当前本地代码与权重的身份**，不等价于论文主表复现

## 1. 论文与代码版本

| 项 | 核验结果 |
|---|---|
| 论文 | *Multiplexing Neural Audio Watermarks with Adaptive Routing* |
| 作者 | Zheqi Yuan, Yucheng Huang, Guangzhi Sun, Zengrui Jin, Chao Zhang |
| arXiv | 2511.02278；v1 2025-11-04，v2 2026-03-10，v3 2026-10-05 |
| 发表 | Camera-ready accepted at 2026 IEEE Spoken Language Technology Workshop (SLT) |
| 许可 | 论文 CC BY-NC-ND 4.0；上游代码 Apache-2.0 |
| 仓库 HEAD | `640465b727dbf671fc967841a7c3fea96070738e` |
| 论文形状的历史提交 | `cebe3e65262795be0e392a993b3eda501b0b4718`（tag `v0.2.0-latent600`） |
| HEAD 与历史关系 | 历史提交是 HEAD 的祖先 |

上游 **HEAD 已不是论文的双水印复用实现**：当前包为 `src/masknet_watermark`（单水印 presence 包），HEAD 中 PerTh/AudioSeal 相关提及为 0，也没有双残差路由代码。论文形状的流水线只存在于历史提交 `cebe3e6`，本仓库通过同级工作树 `history-cebe3e6/` 使用它。

历史提交中的训练脚本 `train_mask.py` 是**显式占位符**：

```
"""Placeholder for the manuscript-aligned MaskNet training recipe."""
raise SystemExit('Not implemented: manuscript-aligned MaskNet training recipe and validated weights are pending. Network and checkpoint-based evaluation are available.')
```

历史 README（`a7e8fc9`）自己也写明：

- `MaskNet network | Implemented`
- `Adapted AudioSeal + PerTh through MaskNet evaluation | Implemented`
- `Manuscript-aligned MaskNet training | Explicit placeholder`

因此：**作者没有公开论文对齐的 MaskNet(A,P) 训练代码与权重**。

## 2. 本仓库实际拥有的东西

### 2.1 权重

| 文件 | 字节 | SHA256 | 身份 |
|---|---:|---|---|
| `weights/generator.pt` | 58,770,103 | `5c23ee044b2c8c87896ab06c7d2d350375463679e999bddbc62283e91fd58933` | 发布版 step-600 **适配生成器**（AudioSeal + SpeechTokenizer 改造链路） |
| `weights/detector.pt` | 34,623,725 | `b7b3df1beb4e4c10fae2bd77fb78c9fba2ef814db57067ee04f9af728e7d96c9` | 发布版 step-600 **适配检测器** |
| `weights/masknet.pt` | 70,749 | `58e35d1840029f306b6534134d75352f6c06b4765a3c167a2b4db72bc7867991` | 历史 `v0.2.0-latent600` 路由器；发布说明明确它**没有**随 AudioSeal 适配重训 |
| `weights/converted/generator_base.restricted.pt` | 58,751,848 | `ad3ffcd495855b3f204b9aca17e4547c83ee85e6d591a0a70979492997aede66` | 官方 AudioSeal base 生成器的**架构转换副本** |
| `weights/converted/detector_base.restricted.pt` | 34,614,683 | `448045ea6024a1835998edba6065b0977b63cef15e8b23244410a5d44866d3de` | 官方 AudioSeal base 检测器的**架构转换副本** |

### 2.2 MaskNet 结构

配置来自历史工作树 `configs/masknet.json`：

```json
{"channels": 32, "layers": 3, "kernel_size": 15, "activation": "sigmoid"}
```

- 结构：`Conv1d(1→32) → Conv1d(32→32) → Conv1d(32→2)`，逐采样点 sigmoid 掩码
- 参数量：16,866
- 输出：两个通道，历史代码只实现了 `MaskNet_AT_P` 的应用：

```python
waves['MaskNet_AT_P'] = x + m[:, :1] * da + m[:, 1:2] * dp
```

历史提交中**不存在** `MaskNet_A_P`（把同一路由器用于官方 A + P）的代码路径。本仓库的 `MaskNet_A_P` 只是把历史路由器套到 A+P 上的诊断，不是论文方法。

### 2.3 动态掩码核验（3 条真实语音）

对 `test:5694-64029-0028`、`test:6313-76958-0021`、`test:6241-66616-0010` 三条真实 LibriSpeech dev-clean 语音，加载历史 `masknet.pt`，统计两个通道：

| 样本 | 通道 A 均值 | 通道 P 均值 | 掩码和均值 | 与 Parallel 残差功率差 | 与 Parallel 的 SNR 差 |
|---|---:|---:|---:|---:|---:|
| 5694-64029-0028 | 0.99804 | 0.999999 | 1.99804 | -67.7 dB | +0.0008 dB |
| 6313-76958-0021 | 0.99792 | 0.999999 | 1.99792 | -66.3 dB | +0.0011 dB |
| 6241-66616-0010 | 0.99806 | 0.999999 | 1.99805 | -69.6 dB | +0.0005 dB |

两个通道都饱和在约 1，掩码和约 2；路由输出与直接并联（Parallel）的残差差在 -61 ~ -70 dB 量级，PESQ/STOI 差异在小数点后三位。**这不是论文描述的自适应路由行为，等价于近乎恒等的直接相加。**

## 3. 方法身份表

| 标签 | 当前实现 | 论文中的角色 | 身份判定 | 允许的表述 |
|---|---|---|---|---|
| **A** | `base_gen` + `base_det`（官方 AudioSeal base） | 论文主方法中的 AudioSeal 分支 | **论文对齐的单水印系统** | 可称为官方 AudioSeal 基线 |
| **A_T** | `weights/generator.pt` / `detector.pt`（step-600 适配版，含历史 `constrain(..., "calibrated")` 与功率上限） | 论文的 SpeechTokenizer 适配 AudioSeal（A_T），不是论文主表的 A | **论文组件的部分复现**：权重来自作者发布，但属于适配分支；历史约束代码是否与论文最终配置一致未验证 | 必须写成 A_T，不能冒充论文主 A |
| **P** | PerTh 隐式水印器；`apply_watermark` 嵌入，`get_watermark` 返回**解码器置信度** | 论文的 PerTh 分支 | **生成器可用；检测器不可用**。PerTh 没有独立检测器，P 分数是逐音频标量解码置信度 | 必须注明“P 为 decoder confidence，不是独立检测器” |
| **Parallel_A_P** | `x + δ_A + δ_P`，α=1 | 论文 Eq.1 直接并联基线 | **论文对齐的基线** | 可称 Parallel A+P |
| **Parallel_AT_P** | `x + δ_A_T + δ_P` | 论文没有这个主表项 | **诊断项 / 部分适配组合** | 不能当作论文 Parallel 结果 |
| **PA-TFM** | 本项目 `scripts/patfm.py`（独立实现 Eq.4 结构） | 论文 training-free 路由方法 | **独立实现 / 未验证**。8+ 个常量是本项目自选，论文未给全；没有论文官方实现可对照 | 只能写“本项目 PA-TFM 独立实现”，不能声称复现论文 PA-TFM 数值 |
| **MaskNet(A,P)** | 无 | 论文学习式路由主方法 | **NOT AVAILABLE**：没有权重、没有训练代码，历史代码也没有 A+P 应用路径 | 绝对不能声称复现 |
| **MaskNet(A_T,P)** | 历史 `masknet.pt` 套在 A_T+P 上 | 历史发布版的适配组合 | **历史实现 / 非论文验证权重**。掩码饱和、输出≈Parallel | 只能作为诊断和负结果；不能当论文 MaskNet |

> **平台 `audio_seal` 的标签规则（2026-11-27 补充）**：Web 服务（`backend/pipeline.py`）实际加载 `weights/generator.pt` / `weights/detector.pt`（step-600 适配权重，A_T），不是本表中的官方基座 A。因此平台页面只能写“适配 AudioSeal（A_T）”；本表中的 A 仅用于离线 formal30 基准，且与 A_T 分开报告。页面文案、服务 `caliber`、README 与个人报告已按此同步修正，审计见 `docs/METHOD_DISPLAY_AUDIT.md`。

## 4. 与论文实验口径的差异

1. **数据不同**：论文用 LibriSpeech test-clean 与 Common Voice；本阶段用 LibriSpeech **dev-clean**，且 10 位测试说话人来自 A095 的随机目标池。
2. **A 的分支不同**：前端 `audio_seal` 方法当前用 A_T，而不是官方 A；A 只在基准脚本中出现。
3. **P 的分数不同**：论文的 P 分数定义为非取整 decoder confidence；本仓库按此实现，但 PerTh 没有独立检测器，阈值语义与 AudioSeal detector 不同。
4. **PA-TFM 常量不同**：`n_fft=512, hop=128, lsnr_lo_db=-6, lsnr_hi_db=12, quiet_win=513, quiet_amp=0.01, tonal_offset=0.5, rho=0.5, smooth_kernel=3` 均为本项目自选。
5. **MaskNet 不可用**：论文的训练配方与权重均未公开；历史权重是适配前发布版，且动态核验显示近恒等。
6. **阈值口径不同**：历史 `evaluate.py` 的 `calibrated_any` 使用每检测器 0.5% Bonferroni 预算；论文是**联合扫描**使系统 FPR≤1%。两者不能混写。

## 5. 结论

- 当前可以**可信地**做官方 AudioSeal（A）、适配版 A_T、PerTh（P）、直接并联（A+P）的推理与对比。
- 当前**不能**声称复现论文的 MaskNet 主结果，也**不能**声称 PA-TFM 与论文数值对齐。
- MaskNet(A_T,P) 只能作为“历史发布权重诊断”，并应如实报告其近恒等行为；这本身是一个可写入报告的负结果。
- 后续所有表格、图、README 必须沿用本文件的标签；`A_T` 不得简写成 `A`，`PA-TFM` 必须带“独立实现”限定，`MaskNet_AT_P` 必须带“历史权重/未验证”限定。