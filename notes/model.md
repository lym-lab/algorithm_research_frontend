# DiscreteWM Lite：唐丹霖模型、训练与联调说明

> 对应论文：Speech Watermarking with Discrete Intermediate Representations（AAAI 2025，arXiv:2412.13917v1）。
>
> 当前状态：核心模块、两阶段训练脚本和统一推理 API 已完成；LibriTTS 60 分钟数据包上的两阶段各 5000 步训练、验证集选择及独立测试集评估均已完成。结果与后续改进方向如下。

## 0. 课程选题背景与复现范围

### 0.1 选题信息

| 项目 | 内容 |
| --- | --- |
| 论文题目 | Speech Watermarking with Discrete Intermediate Representations |
| 发表 venue | Proceedings of the AAAI Conference on Artificial Intelligence（AAAI 2025） |
| 研究模态 | Audio／语音 |
| 任务类型 | 音频后置水印：在已有语音上嵌入水印，再从音频中独立提取 |
| 课程选题登记 | 难度 9，困难；资源项不计入四维难度总分 |
| 本次复现路径 | 原文音频信息隐藏任务，聚焦语音水印嵌入与提取；不要求 TFG 实验 |

选题原表没有提供可核验的 GPU 型号、最低显存和耗时数值，并标注登记时“未运行或训练”。**该表述只代表选题登记时点，不代表当前项目进度。** 已完成小规模 LibriTTS 子集上的真实训练与诊断实验，正式Stage2权重已选定，但没有达到稳定水印恢复效果。

### 0.2 研究背景

语音生成、语音转换和音频传播降低了内容复制与再分发的成本，也给版权保护、来源追踪和完整性验证带来挑战。后置水印不要求参与语音生成过程，而是在已有音频中嵌入一组可提取的比特信息。因此，系统需要同时考虑嵌入后的音质、提取正确率、对常见音频处理的鲁棒性，以及水印容量和定位方式。

传统方法通常直接在波形或频谱中嵌入信号。DiscreteWM 的核心思路是先把语音频谱映射为帧级离散 Token，再利用 Token ID 与二进制水印之间的模运算关系进行嵌入：bit 0 对应偶数 Token，bit 1 对应奇数 Token。Masked Decoder 将修改后的离散表示恢复为语音；Localizer 和 Restorer 分别负责定位重建帧和恢复 Token 奇偶性；Manipulator 则在满足奇偶性约束的候选 Token 中选择更合适的替换结果。

这一方法的研究价值在于，水印不再只是外加的简单信号，而是与语音的离散中间表示结合。其实现难点也不仅是“修改 Token ID”：替换后的 Token 必须能被 Decoder 转换为仍含目标信息的语音，Restorer 还必须从独立读取的音频中恢复这些信息。任何一个环节失效，最终 BER 都可能接近随机水平。

### 0.3 本次课程的实现边界

本次优先复现原文的音频信息隐藏主链路：输入合法语音和水印比特串，输出带水印 WAV；随后仅凭带水印 WAV、权重和公开参数提取水印，并计算 BER。暂不将 TFG 实验、AI 生成语音检测、Z-test 或论文全部攻击场景作为必做内容。

早期小规模实验使用 100 条训练音频和 12 条验证音频，没有独立 test 集。以下均为同一验证集、固定水印 `10110010`、seed 42、PCM16 写盘后重读的真实结果；SNR 为“平均值 / 最低值”，修改位保留率只统计嵌入时需要改变 Token 奇偶性的位。

| 实验 | 权重步数 | BER | 完整正确样本 | 修改位保留 | SNR（dB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始第一阶段 1000 步 | best 400 | 51.04%（47/96 正确） | 0/12 | 3/50 | 31.7216 / 26.8980 |
| 原始训练目标 + CVQ 的 400 步对照 | best 250 | 52.08%（46/96 正确） | 0/12 | 7/54 | 29.8795 / 25.4873 |
| 加入替换 Token 的 200 步对照 | 200 | 46.88%（51/96 正确） | 0/12 | 0/48 | 29.4580 / 25.0319 |
| 替换 Token + 可微 Token 回环 | best 100 | 50.00%（48/96 正确） | 0/12 | 0/48 | 28.3388 / 24.0758 |
| 替换 Token + 可微 Token 回环 | last 200 | 50.00%（48/96 正确） | 0/12 | 7/48 | 27.7772 / 23.7827 |
| 替换 Token + CVQ 动态码字更新 | 200 | 50.00%（48/96 正确） | 0/12 | 9/53 | 29.7562 / 25.3516 |

回环实验相对上一轮只新增 `token_cycle_weight=1.0` 和 `token_cycle_temperature=1.0`，其余训练设置不变。最佳与末次权重的全部带水印验证样本都提取为 `11111111`；训练中多次出现 perplexity=1.0，说明码本进一步塌缩。回环损失没有带来可用 BER，且平均 SNR 低于原始实验。

CVQ 实验在替换 Token 对照的基础上仅增加在线码字更新，回环损失保持关闭。第 200 步验证的码本使用率为 20.05%、perplexity 为 8.547，分别高于无 CVQ 对照的 5.60% 和 1.792，说明码本塌缩有所缓解；修改位保留也从 0/48 变为 9/53。但全部带水印样本仍提取为 `11111111`，BER 为 50.00%，没有完整正确样本，因此不能称为有效模型。CVQ 的结果支持继续排查 Restorer 常数输出和重建后 Token 保留问题，不支持宣称水印性能提升。

该早期诊断期间第二阶段暂停，后续60分钟训练见第6.1与7节。不同实验的总损失组成不同，不能直接用总损失跨实验判断优劣。这些数值仅用于问题定位和对照实验，不能与论文正式结果比较，也不能宣称核心方法已经成功复现。

### 0.4 Restorer 常数输出诊断

只读诊断使用三个既有权重，在 100 条训练音频上以 eval 模式重放掩码和替换 Token 过程（mask ratio=0.3、manipulation probability=0.5、无攻击），没有更新任何参数。`target 1` 表示奇数 Token；固定验证仍使用 12 条音频和平衡水印 `10110010`。

| 权重 | 原始 Token 为 1 | 全帧目标为 1 | 掩码帧目标为 1 | 掩码帧预测为 1 | 掩码帧准确率 | 固定验证预测为 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 best 400 | 37.28% | 41.14% | 50.53% | 40.12% | 49.54% | 38.54% |
| 替换 Token 200 | 99.66% | 84.69% | 49.60% | 89.57% | 49.59% | 88.54% |
| CVQ 200 | 71.40% | 64.84% | 49.24% | 100.00% | 49.24% | 100.00% |

由此可见，整体 restoration accuracy 高并不代表水印恢复成功：模型可以依靠未掩码帧获得较高的全帧准确率，而掩码帧仍接近随机。CVQ 的掩码目标基本平衡，因此不能简单归因于掩码类别不平衡，也不宜直接对掩码损失使用 `pos_weight`。

CVQ 固定验证的 logit 最小值仍为 0.1058，所以全部输出 1 是阈值意义上的常数预测，不是网络代码强制输出。目标 0 和目标 1 的平均 logit 分别为 0.8876 和 0.7584，没有形成有效区分；输出层 bias 仅为 0.0768，也不能把问题单独归咎于 bias。

为验证上述判断，已把恢复损失拆成掩码帧与非掩码帧两项，并在独立的 50 步实验中设置 `masked_restoration_weight=3.0`。此时恢复损失为 25% 非掩码帧均值加 75% 掩码帧均值；除该权重外，与同步数 CVQ 对照配置一致。两组均使用 best 50 权重和相同的 12 条真实验证音频。

| 同步数 50 步实验 | 掩码帧准确率 | BER | 完整正确样本 | 带水印输出 | 修改位保留 | 重编码奇偶正确 | Restorer 与重编码一致 | SNR 平均 / 最低（dB） |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| CVQ 对照 | 52.7074% | 50.00%（48/96 正确） | 0/12 | 全部 `00000000` | 12/55（21.82%） | 43/96 | 73/96 | 28.5407 / 24.2356 |
| CVQ + 掩码恢复加权 3.0 | 50.1510% | 50.00%（48/96 正确） | 0/12 | 全部 `00000000` | 16/51（31.37%） | 47/96 | 61/96 | 28.5036 / 24.1907 |

加权实验的固定验证 logit 范围为 -0.5002 至 -0.0744，目标 0 和目标 1 的平均 logit 分别为 -0.2245 和 -0.2380，仍未形成有效区分，只是常数预测从其他实验的全 1 变为全 0。修改位保留数量有所增加，但两组需要修改的目标位总数不同，且 BER、掩码帧准确率和 SNR 均未改善，因此**该诊断未通过，不扩展为 200 步**。完整记录见 `results/model/stage1_masked_restoration_diagnostic/` 和 `results/model/restorer_diagnostic/summary.json`。

### 0.5 单帧重建与回环梯度诊断

为排除多帧同时重建的相互干扰，`discretewm_lite.diagnose_single_frame` 对每条验证音频只重建一个固定选中帧，并分别测量 Decoder 输出频谱、内存 iSTFT/STFT 回读和 PCM16 写盘重读。原始 best 400 权重与冻结 Encoder 的奇偶回环 50 步权重结果如下；每格均为 12 次单帧实验的计数。

| 权重与条件 | Decoder 直接精确 Token | PCM16 后精确 Token | Decoder 直接奇偶正确 | PCM16 后奇偶正确 | 直接 / 内存回读同 Token | 内存 / PCM16 同 Token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 best 400：不替换 | 10/12 | 10/12 | 10/12 | 10/12 | 12/12 | 12/12 |
| 原始 best 400：强制反奇偶替换 | 0/12 | 0/12 | 2/12 | 2/12 | 12/12 | 12/12 |
| 冻结奇偶回环 50：不替换 | 5/12 | 9/12 | 10/12 | 11/12 | 7/12 | 12/12 |
| 冻结奇偶回环 50：强制反奇偶替换 | 0/12 | 0/12 | 2/12 | 1/12 | 7/12 | 12/12 |

原始权重的单帧结果表明，PCM16 量化不是主要丢失点；Decoder 在替换 Token 后仍倾向恢复原 Token 对应的频谱。训练代码中，被替换 Token 的帧仍以原始频谱和原始波形计算重建损失，这与“让重建音频表达新 Token 奇偶性”的目标存在直接冲突。原始权重单帧替换后的 Restorer 正确数为 0/12，但它与重编码奇偶一致为 10/12，也说明不能把全部问题归咎于 Restorer。

此前回环损失只 detach 码本，没有冻结 Encoder，因而可以通过改变 Encoder 降低精确 Token 回环难度。新增 `token_cycle_freeze_encoder=true` 后，回环梯度仍能到达 Decoder，但不更新 Encoder。第 50 步验证 perplexity 从未冻结精确回环的 2.8605 提高到 9.1202，说明塌缩有所缓解；这只是机制诊断，不代表水印性能提升。

在冻结 Encoder 的基础上，又将精确 128 类 Token 回环改为按偶数/奇数码字分组边缘化的二分类回环，进行同步数单变量对照：

| 冻结 Encoder 的 50 步实验 | 回环损失 | 回环准确率 | perplexity | 掩码恢复准确率 | BER | 修改位保留 | SNR 平均 / 最低（dB） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 精确 Token 回环 | 4.8426 | 21.04% | 9.1202 | 51.84% | 48.96%（49/96 正确） | 2/49 | 28.5053 / 24.1713 |
| 奇偶分组回环 | 0.6931 | 48.76% | 11.0723 | 49.61% | 46.88%（51/96 正确） | 6/51 | 28.5006 / 24.1716 |

奇偶回环损失接近二分类随机水平，单帧替换保留仍未改善，且两组均无完整正确样本。BER 的小幅变化不足以证明有效学习，因此不扩展为 200 步。结果保存在 `results/model/single_frame_original/`、`results/model/single_frame_parity_cycle/`、`results/model/stage1_frozen_cycle_diagnostic/` 和 `results/model/stage1_parity_cycle_diagnostic/`。

### 0.6 论文训练流程复核与第二阶段诊断

重新核对正文式（1）—（4）及附录 A.3 后，论文第一阶段明确包含掩码重建、VQ、Localizer 和 Restorer；第二阶段才训练 Manipulator，按未掩码 Token 上下文预测原 Token 分布，再在指定奇偶集合中采样。**论文没有描述本轻量实现自行添加的随机反奇偶训练或 Token 回环损失。** 因此，第 0.5 节发现的监督冲突来自当前扩展实验，不能归咎于论文；同时，最近同奇偶码字只是本项目的对接 fallback，不能用它替代 Manipulator 来完整评价论文方法。

基于原始 best 400 第一阶段权重，已补做 200 步第二阶段诊断。best 150 的验证损失为 0.8026、掩码 Token 准确率为 66.47%；last 200 的损失为 0.8239、准确率为 69.37%，但最佳权重按验证损失仍选择 150。两个权重的实际替换选择完全相同。

| 第二阶段权重 | BER | 完整正确样本 | 修改位保留 | Restorer 与重编码一致 | SNR 平均 / 最低（dB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| best 150 | 51.04%（47/96 正确） | 0/12 | 3/50 | 91/96 | 31.5805 / 26.8803 |
| last 200 | 51.04%（47/96 正确） | 0/12 | 3/50 | 91/96 | 31.5805 / 26.8803 |

在 50 个必须改变奇偶性的位上，Manipulator 的选择全部不同于最近同奇偶 fallback，证明此次评估确实走了第二阶段路径。主要替换为 116→41 和 41→116：前者 31 次全部重编码回 116；后者 15 次中有 13 次重编码回 41，两组保留数均为 0。说明当前 Decoder 对这些替代 Token 不具备可用的奇偶保持能力。该诊断不扩展为 1000 步，完整记录位于 `results/model/stage2_original_best400_diagnostic/`。

### 0.7 Decoder Token 敏感度、码字覆盖与全候选诊断

新增 `diagnose_decoder_sensitivity`，在同一验证帧上比较原 Token 与最近反奇偶 Token 的 Decoder 直接输出。`single_frame` 只掩码该帧；`all_masked` 掩码全部帧，用于移除频谱上下文。后者超出训练掩码比例 0.1—0.5，**只能用于机制定位，不是性能指标**。`relative_replacement_log_l1` 是“替换前后预测频谱的平均 L1 变化 / 原 Token 重建误差”的逐样本比值，再对 12 条验证音频取平均。

| 权重与条件 | 平均替换频谱 L1 | 平均原重建误差 | 平均相对变化 | 替换后奇偶正确 | 替换后回到原 Token |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始 best 400：单帧 | 0.0101341 | 0.1190728 | 9.1071% | 2/12 | 10/12 |
| 原始 best 400：全掩码 | 0.0335099 | 0.1511515 | 21.2903% | 2/12 | 10/12 |
| 原始目标 + CVQ best 250：单帧 | 0.0008977 | 0.1102643 | 0.9748% | 0/12 | 7/12 |
| 原始目标 + CVQ best 250：全掩码 | 0.0052802 | 0.1994969 | 2.9177% | 3/12 | 6/12 |

原始 best 400 在 183,749 个训练帧上仅使用 27/128 个码字，全局 perplexity 为 2.6587。单帧诊断中的替换码字 91、42、118、30 在训练集中的出现次数分别为 39、7、0、0，说明最近反奇偶 fallback 会选择极少训练或从未训练的码字。

为隔离这一因素，`configs/stage1_cvq_reconstruction_diagnostic.yaml` 保持原始训练目标、模型结构和数据不变，关闭随机反奇偶与 Token 回环，只启用 CVQ，训练预算为 400 步；最佳验证总损失出现在第 250 步。该权重在训练集上的活跃码字增加到 85/128，全局 perplexity 增加到 9.5342，且本次 12 个替换码字都在训练集中出现过。然而其单帧替换后奇偶正确为 0/12，完整验证 BER 为 52.08%，没有完整正确样本。**CVQ 改善了码字覆盖，但没有解决 Decoder 的替代 Token 响应问题。**

进一步用 `diagnose_candidate_retention` 对每条验证音频的一个固定帧遍历全部 64 个反奇偶候选，共 768 次直接解码／重编码：

| 权重 | 存在至少一个目标重编码奇偶候选的帧 | 同时满足重编码与 Restorer 的帧 | 目标重编码奇偶候选总数 |
| --- | ---: | ---: | ---: |
| 原始 best 400 | 2/12 | 1/12 | 128/768 |
| 原始目标 + CVQ best 250 | 0/12 | 0/12 | 0/768 |

原始权重的 128 个目标奇偶候选集中在两帧，并不表示普遍可嵌入；CVQ 权重的 768 个候选全部未产生目标重编码奇偶。该结果排除了“只要换一个更好的最近码字或继续训练 Manipulator 就能解决”的解释。当前没有依据采用全候选搜索作为工程修补，也不延长本轮 CVQ 训练。记录位于 `results/model/decoder_sensitivity_original/`、`results/model/decoder_sensitivity_cvq_reconstruction/`、`results/model/candidate_retention_original/`、`results/model/candidate_retention_cvq_reconstruction/` 和 `results/model/stage1_cvq_reconstruction_diagnostic/`。

### 0.8 Decoder 最小可学习性实验

新增 `diagnose_decoder_learnability.py`，直接实例化生产代码中的 `MaskedDecoder`，暂时排除真实音频、VQ Encoder、Localizer、Restorer 和 Manipulator。实验固定 128 个随机 Token 向量及对应的 201 维随机频谱模板，两者均不参与训练；每个序列的频谱帧完全由对应 Token 模板决定，只优化 Decoder 的 102,921 个参数。训练使用 24 帧、batch size 16、0.1—0.5 随机掩码、掩码帧 L1、Adam 和学习率 0.001，seed 为 42。

固定验证批次有 16 条序列，每条掩码 7 帧，共 112 帧。除原 Token 输入外，还将 Token 统一替换为 `(token + 1) % 128`，分别计算掩码帧重建 L1、对 128 个固定模板的最近邻精确准确率及替换前后的频谱 L1 变化。预先设定的通过门槛是原 Token 与替换 Token 的最近模板准确率均不低于 95%。

| 步数 | 原 Token 最近模板准确率 | 替换 Token 最近模板准确率 | 原 Token 掩码 L1 | 替换 Token 掩码 L1 | 替换频谱平均 L1 变化 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.8929%（1/112） | 0.0000%（0/112） | 0.930909 | 0.927961 | 0.278817 |
| 300 | 62.5000%（70/112） | 52.6786%（59/112） | 0.667051 | 0.674376 | 0.460853 |
| 500 | 96.4286%（108/112） | 88.3929%（99/112） | 0.565640 | 0.592333 | 0.596360 |
| 700 | 100.0000%（112/112） | 98.2143%（110/112） | 0.483710 | 0.543569 | 0.705797 |
| 1000 | 100.0000%（112/112） | 100.0000%（112/112） | 0.413986 | 0.477048 | 0.803998 |

默认 300 步实验未通过预设门槛，但准确率和替换响应均持续上升，因此不能用该结果判定 Decoder 结构失败。保持模型、固定映射、学习率和门槛不变，独立从头补跑 1000 步后通过；其第 0 和 300 步结果与 300 步实验逐项一致，独立 JSON 核算也确认准确率计数和 `passed` 标记一致。

该结果说明当前 Decoder 结构至少能够学习固定合成 Token—频谱映射，并在 Token 替换后改变输出。真实链路失败更可能涉及输入尺度、码本表示、数据量或训练配置，但这些仍只是后续排查方向，不能由合成实验直接确定原因。下一步应一次只改变一个真实模型变量，优先测量 `log1p` 频谱与 Token 嵌入的量级，而不是立即恢复完整训练或继续第二阶段。**本实验不是水印 BER、真实音频性能或论文级复现证据，也没有保存或修改正式权重。**

复现命令：

```powershell
python -m discretewm_lite.diagnose_decoder_learnability `
  --output results/model/decoder_learnability/summary.json `
  --log results/model/decoder_learnability/train.jsonl `
  --device cpu

python -m discretewm_lite.diagnose_decoder_learnability `
  --steps 1000 `
  --output results/model/decoder_learnability/summary_1000.json `
  --log results/model/decoder_learnability/train_1000.jsonl `
  --device cpu
```

完整逐百步记录位于 `results/model/decoder_learnability/`。

### 0.9 真实链路输入尺度只读诊断

新增 `diagnose_input_scale.py`，分别读取原始 best 400 与原始目标 + CVQ best 250 权重，在 100 条训练音频和 12 条验证音频上测量真实输入。两组使用相同 seed 42 和 mask ratio 0.3，共覆盖 183,749 个训练帧及 24,183 个验证帧。模型保持 eval 模式，没有更新参数或保存权重。

除 `log1p` 频谱、Encoder 特征和 Token 向量的均值、标准差、RMS、绝对均值及范围外，诊断还将 Decoder 第一层 `input_projection` 精确拆成 Token 与掩码频谱两个线性分量；偏置只计入合并结果，不计入任一分量。因此“投影 RMS 比”反映当前已训练权重下的实际输入贡献，而不只是原始张量的尺寸或量级。

| 权重与数据 | 频谱 RMS | Token RMS | Token / 频谱 RMS | 量化 RMSE | Token 投影 RMS | 频谱投影 RMS | Token / 频谱投影 RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 best 400 / train | 0.315268 | 0.052485 | 16.6476% | 0.084415 | 0.043961 | 0.187496 | 23.4463% |
| 原始 best 400 / val | 0.292685 | 0.053176 | 18.1685% | 0.089297 | 0.044601 | 0.172055 | 25.9227% |
| CVQ best 250 / train | 0.315268 | 0.097055 | 30.7850% | 0.044763 | 0.023362 | 0.188474 | 12.3954% |
| CVQ best 250 / val | 0.292685 | 0.096775 | 33.0644% | 0.043339 | 0.023308 | 0.169505 | 13.7506% |

原始权重的 Token RMS 明显低于频谱，且训练集量化 RMSE 高于 Token RMS；CVQ 提高 Token RMS 并降低量化误差，但其第一层 Token/频谱投影 RMS 比反而更低。验证集趋势一致。独立核算确认两组频谱统计完全相同、帧数与权重 SHA-256 匹配，表中投影比值与 JSON 原始统计一致。

这些结果说明**原始 Token 量级不能直接代表其对 Decoder 的有效影响，训练后的投影权重必须一起考虑**。当前可以确认“Token 投影分量弱于频谱分量”这一现象，但不存在已验证的最优比例，也不能据此认定尺度失衡就是唯一根因；网络原则上可以通过学习权重适应不同输入尺度。下一步若继续排查，应先对既有权重做只读 Token 增益扫描，单次只改变一个增益系数，观察替换响应是否随之改变，再决定是否值得进行从头单变量训练。任何尺度调整都必须重新验证真实音频、BER 和音质。

复现命令：

```powershell
python -m discretewm_lite.diagnose_input_scale `
  --checkpoint checkpoints/stage1.pt `
  --label original_best400 `
  --output results/model/input_scale_original/summary.json `
  --device cpu

python -m discretewm_lite.diagnose_input_scale `
  --checkpoint checkpoints/stage1_cvq_reconstruction_diagnostic/stage1.pt `
  --label cvq_reconstruction_best250 `
  --output results/model/input_scale_cvq_reconstruction/summary.json `
  --device cpu
```

完整统计位于 `results/model/input_scale_original/` 和 `results/model/input_scale_cvq_reconstruction/`。

### 0.10 Token 增益扫描与本轮排查收尾

新增 `diagnose_token_gain.py`，对两组既有权重的所有 Decoder Token 向量分别乘以 1、2、4、8，Encoder 和全部参数保持不变。仍在第 0.7 节的 12 个固定验证帧上只掩码一帧；每档既检查最近反奇偶 Token，也遍历全部 64 个反奇偶候选，因此每档每组权重均执行 768 次候选直接解码／重编码。该实验是 necessary-condition 筛查，不把直接输出当作正式水印结果。

| 权重 | 增益 | 最近候选直接精确 | 最近候选直接奇偶正确 | 有目标奇偶候选的帧 | 目标奇偶候选数 / 768 | 有联合候选的帧 | 平均替换频谱 L1 | 原 Token 平均重建 L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 best 400 | 1× | 0/12 | 2/12 | 2/12 | 128 | 1/12 | 0.010134 | 0.119073 |
| 原始 best 400 | 2× | 0/12 | 2/12 | 2/12 | 128 | 1/12 | 0.018169 | 0.122608 |
| 原始 best 400 | 4× | 0/12 | 2/12 | 2/12 | 128 | 1/12 | 0.033882 | 0.138297 |
| 原始 best 400 | 8× | 0/12 | 1/12 | 2/12 | 67 | 1/12 | 0.066877 | 0.174848 |
| CVQ best 250 | 1× | 0/12 | 0/12 | 0/12 | 0 | 0/12 | 0.000898 | 0.110264 |
| CVQ best 250 | 2× | 0/12 | 0/12 | 0/12 | 0 | 0/12 | 0.001785 | 0.111214 |
| CVQ best 250 | 4× | 0/12 | 0/12 | 0/12 | 0 | 0/12 | 0.003609 | 0.115895 |
| CVQ best 250 | 8× | 0/12 | 0/12 | 0/12 | 0 | 0/12 | 0.007741 | 0.132335 |

增大增益确实增强了替换前后的频谱响应，但没有产生可泛化的目标奇偶保留。原始权重的目标奇偶候选始终集中在同样 2/12 帧，最近候选精确重编码始终为 0/12；虽然重编码与 Restorer 的联合候选计数从 3 增至 13 后回落至 10，它们始终只来自同一帧，不能解释为 12 条样本上的普遍改善。8× 还使原 Token 重建误差明显增加。CVQ 在四档共 3,072 个候选中仍未产生任何目标重编码奇偶，Restorer 的局部正确不能替代这一必要条件。

增益为 1× 的结果已与第 0.7 节既有敏感度及全候选 JSON 逐项交叉核对一致，帧数、候选数和权重 SHA-256 也已独立核算。由于 Decoder 直接输出的必要条件没有改善，本轮**不增加 Token 缩放配置、不保存增益权重、不启动单变量重训，也不继续进行第二阶段**。这不是“模型已修复”的结论，而是排除了简单输入增益作为当前工程修补的依据。

至此，本轮 唐丹霖的代码级机制排查形成闭环：合成实验证明 Decoder 具备最小可学习性；真实链路的码字覆盖、候选保留、输入尺度和 Token 增益诊断均未得到有效水印链路。后续若追求有效性能，需要回到论文第一阶段目标，使用更充分且正式划分的数据重新训练和验证，而不是继续叠加局部工程修补。该早期诊断结果未验证论文级性能。后续正式Stage2权重的真实训练与独立评估见第6.1、7节。

复现命令：

```powershell
python -m discretewm_lite.diagnose_token_gain `
  --checkpoint checkpoints/stage1.pt `
  --label original_best400 `
  --output results/model/token_gain_original/summary.json `
  --device cpu

python -m discretewm_lite.diagnose_token_gain `
  --checkpoint checkpoints/stage1_cvq_reconstruction_diagnostic/stage1.pt `
  --label cvq_reconstruction_best250 `
  --output results/model/token_gain_cvq_reconstruction/summary.json `
  --device cpu
```

完整逐样本结果位于 `results/model/token_gain_original/` 和 `results/model/token_gain_cvq_reconstruction/`。

### 0.11 60 分钟第二阶段权重的实际修改位诊断

在 60 分钟两阶段训练完成后，新增 `diagnose_manipulator_retention.py`，对第二阶段实际选择的全部 96 个 val 水印位追踪同一次 8 帧掩码重建，而不是用最近反奇偶 fallback 代替 Manipulator。训练集全局扫描覆盖 979,396 帧，118/128 个码字活跃，全局 perplexity 为 11.6078；96 个实际选中 Token 均在训练集中出现过，因此此次问题不能归因于 Manipulator 选择了零覆盖码字。

| 49 个必须改变奇偶性的位 | 正确 / 保留数 | 比例 |
| --- | ---: | ---: |
| Decoder 直接输出精确等于所选 Token | 5/49 | 10.20% |
| Decoder 直接输出重编码奇偶正确 | 6/49 | 12.24% |
| 内存 iSTFT/STFT 后重编码奇偶正确 | 10/49 | 20.41% |
| PCM16 写盘重读后重编码奇偶正确 | 10/49 | 20.41% |
| PCM16 后 Restorer 正确 | 15/49 | 30.61% |
| Decoder 直接输出回到原 Token | 36/49 | 73.47% |

内存与 PCM16 的 96 个重编码 Token 全部一致，所以本次 PCM16 量化没有额外改变 Token。全部 96 位的 Restorer 正确数为 61，与第 7 节 val 评估的 61/96 完全一致；逐样本 SNR、磁盘 Token 和 Restorer 位也已交叉核对。主要丢失点在 Decoder 对替代 Token 的响应，Restorer 还有额外误判，但 PCM16 不是本轮瓶颈。

独立的单帧最近反奇偶诊断中，12 个替换全部未精确重编码为所选 Token，11/12 直接回到原 Token。进一步遍历每个验证帧的全部 64 个反奇偶候选，共 768 次直接解码／重编码：只有 1/12 帧存在目标重编码奇偶候选，且 0/12 帧存在同时满足目标重编码奇偶与 Restorer 的候选。因此，当前没有依据把问题简化为 Manipulator 候选排序，也不采用全候选搜索作为推理修补。

第二阶段相对第一阶段只改变 Manipulator 选择，其余网络与参数冻结；val BER 从 45.83% 降至 36.46%，修改位保留从 9/49 增至 10/49，说明该单变量替换有效但幅度有限。当前不据此启动新的训练变量。记录位于 `results/model/libritts_60min_manipulator_retention/`、`libritts_60min_decoder_sensitivity/` 和 `libritts_60min_candidate_retention/`。

复现命令：

```powershell
.\.venv\Scripts\python.exe -m discretewm_lite.diagnose_manipulator_retention `
  --checkpoint checkpoints/libritts_60min_stage2/stage2.pt `
  --manifest data/libritts_60min/manifest.csv `
  --output results/model/libritts_60min_manipulator_retention/summary.json `
  --audio-dir outputs/libritts_60min_manipulator_retention --device cpu
```

## 1. 当前交付边界

| 分工项 | 当前产物 | 状态说明 |
| --- | --- | --- |
| A01 论文方法与附录 | 本文第 2、9 节 | 已核对方法、附录 A/B/D；作者 GitHub 未提供实现 |
| A02 STFT/iSTFT | `discretewm_lite/audio.py` | 24 kHz、FFT/window=400、hop=80；往返测试通过 |
| A03 VQ Encoder | `models/networks.py` | 1D 卷积残差编码器，不降采样 |
| A04 Codebook/VQ | `models/vq.py` | 128 码字、straight-through、可选 CVQ 在线低使用码字更新、使用率与 perplexity |
| A05 Masked Decoder | `models/networks.py` | Token 向量与被掩码频谱拼接，仅重建掩码帧 |
| A06 Localizer/Restorer | `models/networks.py` | 独立逐帧定位与奇偶恢复网络 |
| A07 Manipulator | `models/networks.py`、`selection.py` | 非自回归掩码 Token 预测；奇偶约束候选选择 |
| A08 第一阶段训练 | `train_stage1.py` | 重建、多分辨率 STFT、VQ/CVQ、定位、恢复及真实日志；支持验证点断点续训 |
| A09 第二阶段训练 | `train_stage2.py` | 冻结第一阶段，仅训练 Manipulator；支持验证点断点续训 |
| A10 推理接口 | `api.py`、`infer.py` | 冻结的 `embed`/`extract` 签名，可独立 import 和跨进程运行 |
| A11 模块与模型验证 | `discretewm_lite/tests/`、`diagnose_*.py`、`evaluate_fixed.py` | 当前 20 项自动测试通过；支持确定性验证、train/val/test 分流评估及 PCM16 写盘重读 |
| A12 技术说明 | 本文 | 方法、复现差异及失败边界 |

## 2. 为什么这样复现

### 2.1 核心不是直接修改 WAV 的某一位

论文先将语音频谱编码为离散 Token。嵌水印时，将选中帧的 Token ID 调整为与比特一致的奇偶性：bit 0 对应偶数 ID，bit 1 对应奇数 ID。解码器再把修改后的离散序列恢复为频谱，结合原始相位做 iSTFT。

这样做保留的是论文的“离散中间表示 + 模运算关系”核心，而不是把 吴涵语的传统量化奇偶性基线改名成 DiscreteWM。

### 2.2 为什么需要 Masked Decoder

只替换某些帧的 Token，其他帧保留原始频谱。解码器同时看到 Token 向量和未掩码帧的上下文，学习目标是被掩码帧的原始频谱。这样可以减少整段重合成带来的额外失真。

### 2.3 为什么需要 Restorer

正式 `extract` 不能拿到嵌入时的 Token、真实位置或原始音频。Restorer 必须从重新读取的 WAV 所计算的频谱中预测 Token ID 奇偶性，这是水印能够独立提取的必要条件。

### 2.4 为什么 Manipulator 单独训练

第一阶段学习“如何重建并恢复奇偶性”；第二阶段冻结第一阶段，学习给定未掩码 Token 上下文时被掩码 Token 的分布。嵌入时只在符合目标奇偶性的候选 ID 中选择，避免任意替换造成明显音质下降。

第一阶段权重中的 Manipulator 尚未训练，因此推理采用对接协议允许的**最近同奇偶性码字**替代方法。第二阶段权重的 `manipulator_trained=true`，API 才启用 Manipulator。这个区别保存在权重元数据中，不会静默混用。

## 3. 张量与音频约定

- 波形：`[B, L]`，float32，范围为 `[-1, 1]`。
- 线性频谱幅度经过 `log1p`，模型内部形状为 `[B, T, F]`，其中 `F=201`。
- 相位形状为 `[B, F, T]`，iSTFT 时恢复原采样点数。
- Token：`[B, T]`，默认 ID 范围 `0..127`。
- 掩码：`[B, T]` 布尔值，`True` 表示需要重建的帧。
- 对外只接受 24 kHz、单声道、PCM16 WAV；输出保持采样率、声道和采样点数。

采用 log 幅度是为了减小不同频率能量尺度差异；这是本轻量实现的工程选择，不声称与作者未公开实现完全相同。

## 4. 环境与安装

以下命令都在 **Windows PowerShell** 中从**算法根目录**执行，也就是包含 `discretewm_lite/` 和 `configs/` 的仓库根目录。

```powershell
git switch feature/discretewm-model-A

# 2. 创建环境。当前固定依赖已在 Windows / Python 3.13.9 上验证。
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. 安装 唐丹霖的独立依赖。当前清单固定为本次 CPU 验证版本。
python -m pip install -r requirements-model.txt

# 4. 检查接口是否能独立导入。
python -c "from discretewm_lite.api import embed, extract; print('API import OK')"
```

不要把 `.venv`、数据集或账号密钥提交到 Git。CPU 推理可显式设置：

```powershell
$env:DISCRETEWM_DEVICE = "cpu"
```

可选值为 `auto`、`cpu`、`cuda` 或具体 PyTorch 设备；默认 `auto`，代码没有写死 CUDA。

## 5. 数据准备与统一协议

A 不重复下载和划分数据。向 B 获取 `manifest.csv` 及其相对音频文件，格式如下：

```csv
path,speaker_id,split
train/example.wav,speaker_001,train
val/example.wav,speaker_002,val
test/example.wav,speaker_003,test
```

`path` 相对于 manifest 所在目录。优先按说话人划分，避免同一说话人同时出现在训练和测试中造成泄漏。数据本体不提交 GitHub。

修改 `configs/stage1.yaml` 与 `configs/stage2.yaml`：

```yaml
data:
  manifest: /实际路径/manifest.csv
  segment_seconds: 1.0
```

先用少量合法语音做过拟合测试，再扩大数据。原因：小数据过拟合能较快暴露维度、损失、权重保存和提取链路错误；它仍不等于泛化性能。

## 6. 第一阶段训练

```powershell
python -m discretewm_lite.train_stage1 --config configs/stage1.yaml
```

训练内容：

1. 从 WAV 计算 STFT 和 log 幅度。
2. VQ Encoder 产生连续向量，Codebook 选择最近码字。
3. 随机掩码 10%—50% 帧，Masked Decoder 重建这些帧。
4. iSTFT 得到重建 WAV，训练时可施加轻量增益或高斯噪声。
5. Localizer 学习哪些帧被重建；Restorer 学习这些帧的 Token 奇偶性。
6. 优化频谱重建、多分辨率 STFT、VQ、定位、恢复五类损失。

CVQ 默认关闭，原配置行为不变。实验配置通过 `cvq_enabled: true`、`cvq_decay: 0.99`、`cvq_anchor: closest` 和 `cvq_epsilon: 0.001` 启用在线更新：先累计各码字的平均使用率，再让低使用码字以更大权重靠近当前批次中最接近的 Encoder 特征。更新只发生在训练模式，不加入论文明确排除的 CVQ 对比损失；运行平均值不作为推理参数保存，因此旧权重仍可严格加载。可复现实验命令为：

```powershell
python -m discretewm_lite.train_stage1 `
  --config configs/stage1_cvq_experiment.yaml `
  --device cpu
```

`masked_restoration_weight` 默认为 0，严格保持原来的全帧 BCE。权重大于 0 时，恢复损失为 `(unmasked_loss + masked_weight * masked_loss) / (1 + masked_weight)`；例如 3.0 表示 25% 非掩码帧均值加 75% 掩码帧均值。训练日志分别记录 `unmasked_restoration_loss` 和 `masked_restoration_loss`。已完成的 50 步受控诊断可用以下命令复现，但该实验未改善 BER，不应作为正式训练配置：

```powershell
python -m discretewm_lite.train_stage1 `
  --config configs/stage1_masked_restoration_diagnostic.yaml `
  --device cpu
```

回环实验新增两个默认兼容参数：`token_cycle_freeze_encoder` 默认 `false`，设为 `true` 时回环损失不更新 Encoder，但梯度仍可穿过固定 Encoder 到达 Decoder；`token_cycle_objective` 默认 `token`，也可设为 `parity`，将同奇偶码字的 soft-VQ logits 分组边缘化。两个 50 步诊断均未通过，不应作为正式配置：

```powershell
python -m discretewm_lite.train_stage1 `
  --config configs/stage1_frozen_cycle_diagnostic.yaml `
  --device cpu

python -m discretewm_lite.train_stage1 `
  --config configs/stage1_parity_cycle_diagnostic.yaml `
  --device cpu
```

单帧逐级诊断可复现命令如下；它只读取既有权重，不更新参数：

```powershell
python -m discretewm_lite.diagnose_single_frame `
  --checkpoint checkpoints/stage1.pt `
  --manifest data/manifest.csv `
  --output results/model/single_frame_original/summary.json `
  --audio-dir outputs/single_frame_original `
  --device cpu
```

Decoder 敏感度与全局码字使用诊断：

```powershell
python -m discretewm_lite.diagnose_decoder_sensitivity `
  --checkpoint checkpoints/stage1.pt `
  --manifest data/manifest.csv `
  --output results/model/decoder_sensitivity_original/summary.json `
  --device cpu
```

全部反奇偶候选诊断：

```powershell
python -m discretewm_lite.diagnose_candidate_retention `
  --checkpoint checkpoints/stage1.pt `
  --manifest data/manifest.csv `
  --output results/model/candidate_retention_original/summary.json `
  --device cpu
```

统一的 12 条验证音频、PCM16 写盘重读、BER、修改位保留与 SNR 评估：

```powershell
python -m discretewm_lite.evaluate_fixed `
  --checkpoint checkpoints/stage1.pt `
  --manifest data/manifest.csv `
  --output results/model/libritts_1000_original/summary.json `
  --audio-dir outputs/libritts_1000_original `
  --watermark 10110010 --seed 42 --device cpu
```

`evaluate_fixed` 新增 `--split train|val|test`，默认 `val`，保持既有命令行为。模型和超参数选择完成后，可对 manifest 中的独立测试划分运行：

```powershell
python -m discretewm_lite.evaluate_fixed `
  --checkpoint checkpoints/libritts_full_stage2/stage2.pt `
  --manifest data/libritts_full/manifest.csv `
  --split test `
  --output results/model/libritts_full_test/summary.json `
  --audio-dir outputs/libritts_full_test `
  --watermark 10110010 --seed 42
```

输出 JSON 会明确记录 `split` 和评估范围；若所选划分不存在，会直接报错而不是静默退回验证集。

仅启用 CVQ 的 400 步受控诊断配置为 `configs/stage1_cvq_reconstruction_diagnostic.yaml`。它已按第 0.7 节完成验证且未通过，不应作为正式训练配置或直接延长步数。

输出：

- `results/model/stage1/train.jsonl`：逐步真实训练和验证记录。
- `checkpoints/stage1.pt`：验证总损失最优权重。
- `checkpoints/stage1_last.pt`：最近一次验证权重。

先做工程检查：

```powershell
python -m discretewm_lite.train_stage1 `
  --config configs/stage1.yaml `
  --device cpu `
  --max-steps 2
```

`--max-steps 2` 只检查链路。正式训练时去掉该参数，并根据 GPU/CPU 资源调整 batch、steps 和输出路径。

较大数据量训练已提供 `configs/stage1_libritts_full.yaml`：hidden=128、batch size 16、200,000 步、每 1,000 步验证，并启用 CVQ。先准备 `data/libritts_full/manifest.csv`，再运行：

```powershell
python -m discretewm_lite.train_stage1 `
  --config configs/stage1_libritts_full.yaml
```

每次验证都会额外原子写入 `checkpoints/stage1_train.pt`（全量配置对应各自输出目录），其中包含模型、Adam 优化器、当前步数、最佳验证损失、CVQ 平均使用率和 Python/PyTorch 随机状态。中断后继续到 YAML 规定的总步数：

```powershell
python -m discretewm_lite.train_stage1 `
  --config configs/stage1_libritts_full.yaml `
  --resume checkpoints/libritts_full_stage1/stage1_train.pt
```

`steps` 是最终总步数，不是新增步数；也可用 `--max-steps` 临时提高目标。续训会校验模型结构和 CVQ 设置，避免误接不同实验。恢复点为最近一次验证，DataLoader 会重新开启迭代，因此不承诺与完全不中断的运行逐批次一致。`stage1_train.pt` 只用于续训，推理仍读取 `stage1.pt` 或 `stage1_last.pt`。

两阶段训练均使用随机裁剪的训练音频；验证集则使用固定中心裁剪，并在独立随机数上下文中按 `validation_seed`（默认 42）生成固定掩码。每次验证的输入和掩码因此保持一致，验证不会推进 Python、NumPy 或 PyTorch 的训练随机状态，不同步数的验证损失和最佳权重选择更具可比性。

重点观察：验证损失、码本使用率、masked restoration accuracy。若恢复准确率长期接近随机水平，应先排查数据、码本和训练配置，不得伪造 BER。

### 6.1 LibriTTS 60 分钟数据包与当前训练

本轮使用 `A046_MemberA_Training_Data_60min.zip`，30 分钟包的全部条目均包含在 60 分钟包中，因此不重复混合。压缩包 CRC 检查通过，652 条 WAV 全部通过 PCM16、单声道、24 kHz、样本数及 WAV/PCM SHA-256 校验。源训练部分为 640 条、3600.210542 秒，源验证部分为 12 条、80.58 秒。

为了保留独立测试集，将源训练部分中说话人 2518 的 46 条音频全部留出为 test。最终 `data/libritts_60min/manifest.csv` 按说话人隔离，路径均已核验：

| split | 条数 | 时长 | 说话人 |
| --- | ---: | ---: | --- |
| train | 594 | 3262.930171 秒（54.38 分钟） | 1263、3168、6367、6454、669、7190、831、909 |
| val | 12 | 80.579999 秒 | 1462、3000 |
| test | 46 | 337.280377 秒（5.62 分钟） | 2518 |

校验与划分记录见 `results/model/data60/validation.json` 和 `split.json`。数据包、WAV 和 manifest 均不提交 Git。

新增 `discretewm_lite.benchmark_training`，直接调用生产模型与 `stage1_batch`，使用 hidden=128、CVQ、1 秒固定随机波形，对每档 batch size 预热 1 步并测量 3 步。当前 Windows CPU 环境为 PyTorch 2.16.0+cpu、14 个计算线程，无 CUDA：

| batch size | 平均单步耗时 | 预计 1000 步 | 预计 5000 步 |
| ---: | ---: | ---: | ---: |
| 1 | 0.1351 秒 | 2.25 分钟 | 0.19 小时 |
| 2 | 0.1312 秒 | 2.19 分钟 | 0.18 小时 |
| 4 | 0.1735 秒 | 2.89 分钟 | 0.24 小时 |
| 8 | 0.2587 秒 | 4.31 分钟 | 0.36 小时 |

这些是不含真实数据读取和验证的正向、反向及优化器耗时。首轮配置选择 batch size 4，在批内统计稳定性与吞吐量之间折中，训练预算 5000 步、每 250 步验证一次。完整逐次结果见 `results/model/data60/benchmark.json`。

真实 manifest 的 2 步冒烟及从第 2 步续到第 4 步均已通过：训练集 594 条、验证集 12 条，续训日志明确记录 `initial_step=2`，验证随机种子为 42，验证损失均为有限值。日志与摘要位于 `results/model/libritts_60min_smoke/`，其临时权重不提交 Git。

第一阶段复现命令：

```powershell
# 先运行资源基准（可选）
.\.venv\Scripts\python.exe -m discretewm_lite.benchmark_training --device cpu

# 正式训练
.\.venv\Scripts\python.exe -m discretewm_lite.train_stage1 `
  --config configs/stage1_libritts_60min.yaml --device cpu

# 中断后从最近验证点续到 5000 总步数
.\.venv\Scripts\python.exe -m discretewm_lite.train_stage1 `
  --config configs/stage1_libritts_60min.yaml --device cpu `
  --resume checkpoints/libritts_60min_stage1/stage1_train.pt
```

第一阶段 5000 步已于本机 CPU 完成，用时 902 秒，约 33.67 个训练 epoch。最佳验证总损失出现在第 2250 步：总损失 0.407045、掩码恢复准确率 92.43%、定位准确率 99.89%、码本使用率 19.01%、perplexity 6.8337。第 5000 步总损失回升到 0.622462，因此后续使用第 2250 步的最佳验证权重，而不是末步权重。

对最佳第一阶段权重进行 val 固定位置、PCM16 写盘重读评估，结果为：

| 指标 | 结果 |
| --- | ---: |
| BER | 45.83%（52/96 正确） |
| 完整正确样本 | 0/12 |
| 修改位保留 | 9/49（18.37%） |
| 重编码奇偶正确 | 50/96 |
| Restorer 与重编码奇偶一致 | 80/96 |
| SNR 平均 / 最低 / 最高 | 33.7185 / 30.1942 / 38.1196 dB |

未加水印音频的 Restorer 输出仍全部为 `11111111`，但带水印输出已不再全部为常数。掩码帧训练指标与最终水印 BER 仍有明显差距，主要需要继续观察替换 Token 经过 Decoder 后的保留情况。完整结果见 `results/model/libritts_60min_stage1/training_summary.json`、`val_summary.json` 和 `training_curves.png`；test 划分尚未用于本轮模型选择。

## 7. 第二阶段训练

第一阶段权重存在且验证链路正常后运行：

```powershell
python -m discretewm_lite.train_stage2 --config configs/stage2.yaml
```

默认读取 `checkpoints/stage1.pt`，冻结其他模块，仅优化 Manipulator 的掩码 Token 交叉熵。

输出：

- `results/model/stage2/train.jsonl`
- `checkpoints/stage2.pt`
- `checkpoints/stage2_last.pt`
- `checkpoints/stage2_train.pt`：仅供断点续训，不用于推理

较大数据量第二阶段使用 `configs/stage2_libritts_full.yaml`，默认读取全量第一阶段的最佳验证权重，项目初始预算为 50,000 步：

```powershell
python -m discretewm_lite.train_stage2 `
  --config configs/stage2_libritts_full.yaml

# 中断后从最近验证点继续到同一总步数。
python -m discretewm_lite.train_stage2 `
  --config configs/stage2_libritts_full.yaml `
  --resume checkpoints/libritts_full_stage2/stage2_train.pt
```

续训会校验模型结构及来源第一阶段权重的步数。第一阶段仍保持冻结，只恢复 Manipulator 的优化器与训练进度。

60 分钟数据包对应第二阶段配置为 `configs/stage2_libritts_60min.yaml`，初始预算同为 5000 步。只有第一阶段完成并选定验证权重后才启动：

```powershell
.\.venv\Scripts\python.exe -m discretewm_lite.train_stage2 `
  --config configs/stage2_libritts_60min.yaml --device cpu
```

第二阶段 5000 步已完成，用时 248 秒。最佳验证损失为第 5000 步的 0.543731，掩码 Token 准确率 80.99%。两阶段使用相同 val 音频、水印和 PCM16 重读流程，结果如下：

| 第一阶段 / 第二阶段 | BER | 完整正确样本 | 修改位保留 | SNR 平均 / 最低（dB） |
| --- | ---: | ---: | ---: | ---: |
| 第一阶段 best 2250 | 45.83%（52/96 正确） | 0/12 | 9/49 | 33.7185 / 30.1942 |
| 第二阶段 best 5000 | 36.46%（61/96 正确） | 0/12 | 10/49 | 33.7316 / 30.2025 |

预先记录的选择规则为 val BER 优先，其次比较修改位保留和平均 SNR；第二阶段三项均优于第一阶段，因此选择第二阶段权重。随后仅对该权重运行说话人 2518 的独立 test，共 46 条音频、368 个比特：

| 指标 | 独立 test 结果 |
| --- | ---: |
| BER | 42.39%（212/368 正确） |
| 完整正确样本 | 0/46 |
| 修改位保留 | 30/184（16.30%） |
| 重编码奇偶正确 | 188/368 |
| Restorer 与重编码奇偶一致 | 296/368 |
| SNR 平均 / 最低 / 最高 | 32.8903 / 24.2930 / 38.4389 dB |

第二阶段降低了验证 BER，但独立测试仍有 156/368 个错误位，且没有完整正确样本；当前主要问题仍是替换 Token 的重建保留率。完整记录见 `results/model/libritts_60min_selection.json`、两阶段目录下的训练摘要、逐条评估 JSON 和训练曲线 PNG。权重 SHA-256：第一阶段 `0ec18be530b33a4699dfae2cf062159714a5fa24dba3bd0617667824fd609f14`，第二阶段 `df42f51be7ccbcb67aa6ea80b9ae86dae6d609f399e54bf34d9adee0649e6129`。

第一阶段权重仅用于诊断；正式推理统一使用已选定的 Stage2 step5000 权重。已有证据尚不能验证论文中的 Manipulator 音质收益。

原始 best 400 权重上的 200 步第二阶段诊断可用以下命令复现：

```powershell
python -m discretewm_lite.train_stage2 `
  --config configs/stage2_original_best400_diagnostic.yaml `
  --device cpu
```

该实验的 Manipulator 验证损失和准确率已有学习迹象，但最终 BER 51.04%、修改位保留 3/50、完整正确样本 0/12，未通过水印验证，不再延长训练。详见第 0.6 节。

## 8. 统一 Python 推理接口

```python
from discretewm_lite.api import embed, extract

ckpt = "checkpoints/stage2.pt"  # 或第一阶段 checkpoints/stage1.pt
wm = "10110010"

result = embed(
    "samples/input.wav",
    "outputs/wm.wav",
    wm,
    seed=42,
    position_mode="fixed",
    checkpoint_path=ckpt,
)
print(result)

# 正式验收请另开 Python 进程执行，证明无内存缓存依赖。
r = extract(
    "outputs/wm.wav",
    len(wm),
    seed=42,
    position_mode="fixed",
    checkpoint_path=ckpt,
)
print(r)
ber = sum(a != b for a, b in zip(wm, r["watermark"])) / len(wm)
print("BER:", ber)
```

命令行等价形式：

```powershell
python -m discretewm_lite.infer embed `
  samples/input.wav outputs/wm.wav 10110010 `
  --checkpoint checkpoints/stage2.pt --seed 42 --position-mode fixed

python -m discretewm_lite.infer extract `
  outputs/wm.wav 8 `
  --checkpoint checkpoints/stage2.pt --seed 42 --position-mode fixed
```

错误约定：

- 非空 0/1 水印、正整数 bit_length、容量和路径冲突问题：`ValueError`。
- WAV 或权重缺失：`FileNotFoundError`。
- 未支持的位置模式：`NotImplementedError`。
- 权重缺失时不会回退到 吴涵语的基线；误码本身不会抛异常。

`confidence` 是选中帧 Restorer 平均二分类置信度，不表示“整段音频存在水印”的概率，也不是 AI 语音鉴伪分数。

## 9. fixed 与 localized 的真实性边界

### fixed（当前必做）

嵌入和提取只根据帧数、bit_length、seed 独立计算相同的有序帧索引。索引通过 SHA-256 优先级选择，避免依赖进程状态、文件名或 NumPy 随机器版本。它不读取 sidecar，也不接收原始 Token。

该方法要求音频长度和时间对齐保持不变；裁剪、时移可能失败，不能宣称具备盲定位能力。

### localized（可选实现）

嵌入时选择帧并重建；提取时只根据 Localizer 的 top-k 输出选帧，再由 Restorer 恢复奇偶性。top-k 会强制选出 k 帧，因此不能作为水印存在性检测器。正式报告需单独给出定位准确率和恢复误差。

`detect` 和 Z-test 尚未对外启用，因为还需要独立无水印验证集估计误报率和校准阈值。

## 10. 验证命令与当前真实结果

```powershell
$env:DISCRETEWM_DEVICE = "cpu"
python -m unittest discover -s discretewm_lite/tests -v
```

当前 20 项测试覆盖：STFT 往返、模型前向与反向、VQ straight-through 重建梯度、未掩码帧保留、Manipulator 形状与奇偶约束、训练时仅替换掩码帧 Token 奇偶性、可微 Token 回环梯度、冻结 Encoder 时回环梯度仅到达 Decoder、奇偶分组回环公式与梯度、掩码恢复加权公式及默认兼容性和梯度、CVQ 更新公式、CVQ 训练/推理开关、CVQ 梯度与旧权重兼容性、续训模型/优化器/CVQ/随机状态恢复、验证中心裁剪一致性、固定验证掩码及训练随机状态隔离、固定选帧一致性、API 跨进程提取、异常处理。

另已完成真实两阶段续训回归：各先训练 2 步，再从 `initial_step=2` 续到第 4 步。第一阶段与第二阶段的 best/last 均为第 4 步，训练状态中的最佳损失也正确保留；两次确定性验证指标一致，验证前后训练随机状态不变。`--split test` 已用单条临时分流样本完成 PCM16 写盘重读和提取链路检查；该检查只验证分流 wiring，不计作独立测试性能。记录见 `results/model/resume_regression/summary.json` 及两阶段 JSONL。

`results/model/smoke/` 保存了 CPU 上两条合成正弦训练样本、一条验证样本，两阶段各 2 步的真实 JSONL 日志。摘要为：

- 20 项自动测试通过。
- 两阶段训练、验证、权重保存、断点续训和独立嵌入/提取均跑通。
- 输入水印 `10110010`，未充分训练模型输出 `11111111`，BER=0.5。
- 该结果仅说明工程链路可运行，**不是有效模型结果，更不能与论文表格比较**。
- 临时工程权重不进入 Git；正式 Stage2 权重从根 README 的网盘入口单独取得。

## 11. 与原论文的差异和未完成项

1. 默认缩减为 hidden=64、codebook_dim=32、3 个卷积残差块、2 层 Transformer；论文主要结构为 hidden=128、4 层 Transformer。
2. 采用 Table 4/对接文档约定的 128 码字，轻量码向量维度 32；论文附录文字存在维度表述差异，需在报告中说明。
3. 已实现可选的 CVQ 在线低使用码字更新，当前支持确定性的 closest 特征锚点；原配置仍默认使用标准 VQ，且按 DiscreteWM 论文要求不加入 CVQ 对比损失。
4. 当前未实现多周期/多尺度判别器和对抗损失。
5. 多分辨率 STFT 已加入；完整失真集合与批量失真评测由 吴涵语的公共实验模块负责，唐丹霖的训练侧仅提供轻量增益/高斯噪声。
6. 当前没有复现 8×A100、20 万/10 万步训练，也不承诺论文的 PESQ、SNR、BER、RTF 或 150 BPS 指标。
7. 未启用未校准的 `detect`；localized top-k 不等于水印检测。
8. 作者公开仓库当前只有标题，未提供作者源码和权重，因此本实现是独立复现。

## 12. 结论和研究边界

1. 最终两阶段各 5000 步、独立 test 和实际 Manipulator 修改位诊断均已完成；诊断确认主要瓶颈是 Decoder 对替代 Token 的响应，而非零覆盖候选或 PCM16 量化。
2. 后续若继续改进，需要重新设计第一阶段训练实验，使 Decoder 在 val 上能够对替代 Token 产生可重编码的响应；不再把全候选搜索或单纯延长第二阶段作为修补方案。
3. 只有新实验在 val 上同时改善 BER、完整正确样本和修改位保留时，才更新选定权重并重新运行独立 test。
4. 若获得更充分的数据与计算资源，再扩展到 `data/libritts_full/` 和对应 full 配置；统一接口采用现有 `embed`/`extract` 签名，当前选定权重为 `checkpoints/libritts_60min_stage2/stage2.pt`。
5. 研究证据包括两阶段训练曲线、数据划分表、第 6.1/7 节真实指标及第 0.11 节分环节诊断；test 结果不参与模型选择。

正式权重、独立冻结评估及工程运行方式见 [模型说明](../model.md)、[最终复现指南](../docs/FINAL_REPRODUCTION.md)。
