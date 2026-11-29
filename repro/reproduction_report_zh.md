# AlignMark 论文复现报告

2026 年 11 月 25 日。对象为 *Feature-Aligned Speech Watermarking for Robustness to Reconstruction Distortions* 的 arXiv v1 和作者发布权重。本轮完成主模型、五种对照方法、全部 21 种失真、客观音质评测与案例分析。四张表的 316 个数字中有 304 个实测值，90 个在论文显示的两位小数精度下与原文相同。表 IV 的三组消融仍需全量训练，图 3 等待真人答卷。[原论文](https://arxiv.org/html/2606.11828v1) · [作者发布版本](https://huggingface.co/haiyunli/AlignMark/tree/12f44a2d325e83cabc5832e33e3e650247fa7c4c)

[打开四张结果表](results_current/Tables_I-IV.html) · [下载逐格原值、实测值与差值](results_current/paper_comparison.csv) · [逐样本预测与音质记录](results_current/per_sample_results.zip)

## I 引言

用 WavMark、AudioSeal、TimbreWM、VoiceMark 和 WMCodec 的独立结果重绘图 1。每个方法各有 600 条无失真对照和 6 × 600 条重建条件记录。五个基线在六种重建上的平均比特准确率依次为 0.50、0.54、0.75、0.92 和 0.67。[图 1](results_current/Figure_1.png)

## II 方法

| 小节 | 使用的实现 | 运行验证 |
|---|---|---|
| II-A 嵌入器 | 作者的冻结 SpeechTokenizer、16 位消息嵌入、六个门控卷积块，以及 STFT、四层融合网络和 iSTFT | 对作者的 36,241 个采样点，codec 产生 114 帧、每帧 1,024 维的潜变量。最后输出与输入等长。 |
| II-B 解码器 | 作者的 SEANet 编码器、时序权重、六尺度特征金字塔及十六进制分类头 | 作者样例产生 114 个时序分数和 4 × 16 个分类分数。重新嵌入并解码 `1111001110101001`，汉明距离为 0。 |
| II-C 训练损失 | VAD、听觉掩蔽、说话人相似度、潜变量相似度、波形 L1、Mel 频谱、对抗、SI-SNR 和解码交叉熵，系数按论文实现 | 完整模型通过一次参数更新，三种消融配置均通过小样本训练、保存和恢复。去特征金字塔的分支逐元素核对了其输入与作者网络最深层 512 维特征的一致性。 |

论文写的是无量化的 codec 潜变量，实际发布的 `SpeechTokenizer.encode()` 调用了残差向量量化。论文公式把融合系数乘在伪语音上，代码将预测系数乘在原始频谱上，并按实部、虚部分别融合。本次使用作者发布代码和权重。时序权重也沿用代码中的温度 2.0、最小权重 0.01 以及按权重和归一化的聚合方式。[图 2 架构图](results_current/Figure_2.png) · [张量形状与参数量](results_current/architecture_trace.json) · [作者源码及本次实验代码](results_current/source_and_protocol.zip)

作者公开仓库提供嵌入、解码和已训练权重。训练流程按论文重建，VAD 能量阈值、训练失真的具体采样策略和部分不可导操作的梯度近似是本次设定。小样本训练只能验证实现能够优化和续训；独立训练达到的指标仍需全量实验测量。[训练实现](train.py) · [实验设置](README.md)

## III 实验

| 小节 | 已完成 | 等待项 |
|---|---|---|
| III-A 实验设置 | VCTK 0.92 mic1、LibriSpeech test-clean、LJSpeech 1.1 各 200 条。按原始时长分别为 10.90、26.13、22.07 分钟，共 59.10 分钟。六种方法使用同一份清单。 | 全量 VCTK 训练语料。 |
| III-B 鲁棒性 | 表 I 的 84/84 个数和表 II 的 192/192 个数。每种方法运行六种语音重建、十五种传统失真和无失真对照。 | 已完成。 |
| III-C 感知音质 | 表 III 的 24/24 个数。每种方法对 600 条音频计算 NISQA、PESQ、STOI、SI-SNR 和 ViSQOL。图 4 已生成。 | 图 3 的真人 ABX 结果收集中。 |
| III-D 案例分析 | 图 5 使用 `LJSpeech/LJ001-0041`，展示原音频谱和六种方法的水印差分频谱。 | 已完成。 |
| III-E 消融 | 表 IV 完整模型行已得到 4/4 个指标。三个变体已有训练及评测入口。 | 去频谱融合、去 VAD 损失、去特征金字塔的 12 个指标。 |

### III-B 鲁棒性

ACC 按全部正确比特数除以总比特数计算。FAR 以同一测试集的 600 个候选水印计算汉明距离，本次将最小距离并列计为无法唯一归属。同一失真对六种方法使用相同设置并按样本固定随机数。TimbreWM 使用公开的 10 位版本，其余使用 16 位。平均行对同组失真等权平均。[失真及抽样配置](protocol.json) · [逐方法、逐条件覆盖数](results_current/coverage.csv)

| AlignMark 指标 | 论文 | 本次实测 |
|---|---:|---:|
| 六种重建的平均 ACC / FAR | 0.97 / 0.11 | 0.96 / 0.16 |
| 十五种传统失真的平均 ACC / FAR | 0.99 / 0.02 | 0.97 / 0.12 |
| 音高改变的 ACC / FAR | 1.00 / 0.00 | 0.76 / 0.87 |
| 速度改变的 ACC / FAR | 0.94 / 0.21 | 0.89 / 0.48 |

在本次测试中，AlignMark 在两个失真组都取得六种方法中最高的平均 ACC 和最低的平均 FAR。音高和速度是与原文差距较大的条件。本次音高上移 2 个半音，调速用 1.1 倍重采样，音高随速度变化。论文未提供原始抽样清单、载荷和全部失真参数，现有数据无法确定这些差距由哪一项造成。[表 I](results_current/Table_I.csv) · [表 II](results_current/Table_II.csv)

### III-C 感知音质

| AlignMark 指标 | 论文 | 本次实测 |
|---|---:|---:|
| NISQA | 4.31 | 4.37 |
| PESQ | 3.03 | 3.15 |
| STOI | 0.95 | 0.95 |
| SI-SNR（dB） | 12.16 | 12.41 |
| ViSQOL | 4.44 | 3.92 |

本次 ViSQOL 使用 16 kHz 语音模式及 lattice 映射，AlignMark 在六种方法中排第二，AudioSeal 为 4.15。图 4 的误差线采用本次明确定义的 95% 置信区间：按数据集分层、在各层内对音频有放回重抽，共 10,000 次。AlignMark 的区间为 3.897–3.944。图 3 需要 20 位不同听者各做 60 题，主观结果留待真实答卷。[表 III](results_current/Table_III.csv) · [图 4](results_current/Figure_4.png) · [图 4 均值与区间](results_current/Figure_4_intervals.csv)

### III-D 案例分析

取固定清单里首条具有六种方法输出的测试语音。对每种方法计算“带水印音频减原音”，做 512 点 STFT，帧移为 128 个采样点。全部面板共用原音频谱峰值作为 0 dB 参考，显示范围为 −70 至 0 dB。论文没有给出此图的音频编号，本图可追溯到本次清单。[图 5](results_current/Figure_5.png) · [LJSpeech 清单](results_current/LJSpeech_manifest.json)

### III-E 消融

表 IV 中作者权重对应的完整模型行，按全部 21 种失真等权平均，ACC 为 0.96、FAR 为 0.13，PESQ 为 3.15、STOI 为 0.95。论文对应行为 0.98、0.05、3.03、0.95。三组消融的正式配置采用 Adam、学习率 0.00005，每组 300 轮。批量大小 32、2 秒训练片段、128 条验证语音属于本次固定设置。另设同配置从头训练的完整模型对照，其权重与结果单独保存。[表 IV](results_current/Table_IV.csv) · [训练入口](run_ablations.sh)

## IV 结论

本次评测复现了 AlignMark 在六种方法中平均重建鲁棒性领先、客观 ViSQOL 排第二的排序。调音高、调速和 ViSQOL 的绝对数值与论文有明显差异。主观不可感知性和尚待验证的模块贡献分别取决于听者答卷和从头训练的结果。

逐样本核验覆盖 79,200 条解码记录、1,188,000 个水印位和 3,600 个方法与音频的组合。由原始比特独立重算的 ACC 和 FAR 与全部数据库记录一致，现有表格的 304 个数也逐项通过核验。归档包含六个 SQLite 数据库、逐样本 NISQA 与 ViSQOL 输出、三份测试清单和实验配置。运行环境另记录了 GPU、软件版本及 15 个权重文件的 SHA-256。[核验记录](results_current/verification.json) · [逐样本数据包](results_current/per_sample_results.zip) · [环境与权重校验值](results_current/environment.json)
