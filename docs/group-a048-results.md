# A048 组 PaperFast 73k 案例与结果分析

## 同一模型的现场案例

正式模型为 PaperFast Full，seed 119，73,000 步 EMA。用 5 秒原创合成音写入消息 2026，以 1.0 倍强度导出 16 kHz 单声道 PCM16 WAV，再上传输出文件独立检测。

| 项目 | 实测 |
| --- | --- |
| 输入检测分数 | 0.91%，未检出 |
| identity 检测阈值 | 0.9938837289810181（99.38837%） |
| 输出检测分数 | 99.99792%，检出 |
| 写入与独立回读 | 2026 → 2026，16/16 位匹配 |
| 波形 SNR / 裁剪比例 | 15.14 dB / 0% |

课程方法页支持试听、输入和输出的波形对照、独立幅度轴的水印残差，以及逐位回读。波形 SNR 属于本次案例，与下方离线 SI-SNR 的统计口径不同。0.5 倍强度也通过该内置案例的回读，压缩、变速后的低强度鲁棒性仍待验证。 [原音频](../public/samples/group_a048_xattnmark_audio/input.wav) · [带水印音频](../public/samples/group_a048_xattnmark_audio/output.wav) · [检测报告](../public/samples/group_a048_xattnmark_audio/report.json)

## MusicCaps 离线评测

修正包的四张表来自 **final/analysis_119**。16 种编辑平均检测准确率 **96.92%**、TPR **93.85%**、表内 FPR **0.00%**、AUC **0.99970**。平均条件归因为 **94.93%**，10,000 用户池为 **94.72%**。条件归因只统计已经检出的样本，使用候选用户池。离线检测按编辑类型校准阈值，现场 WAV 直接回读用的是 identity 阈值。

变速检测准确率为 **51.97%**，TPR 为 **3.93%**，条件归因为 **19.00%**，10,000 用户池下为 **15.65%**。该项检测 AUC 仍为 **0.99513**，但当前变速阈值 **0.4625685513019562** 下真正率低。AUC 衡量跨阈值的排序能力，单个阈值下的真正率决定本次实际检出表现。

| 模型 | SI-SNR (dB) ↑ | PESQ ↑ | STOI ↑ | ViSQOL ↑ | 残差响度 (LUFS) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整模型 | 13.03 | 2.590 | 0.921 | 4.630 | −29.96 |
| 去掉 TF 损失 | 9.58 | 2.423 | 0.963 | 4.439 | −21.46 |
| 固定 γ | 12.76 | 2.564 | 0.919 | 4.620 | −29.71 |

去掉 TF 损失后，SI-SNR 降低 **3.45 dB**、ViSQOL 降低 **0.191**、残差响度增加 **8.50 LUFS**，STOI 略升。固定 γ 后 SI-SNR 降低 **0.27 dB**，单次结果无法确定差异是否稳定。论文完整模型报告 SI-SNR **29.00 dB**、PESQ **4.43**，本组结果仍存在音质差距。

- [Table 1：各编辑的检测与归因](../algorithms/group_a048_xattnmark_audio/results/Table1.csv)
- [Table 4：音质与损失消融](../algorithms/group_a048_xattnmark_audio/results/Table4.csv)
- [Table 6：检测准确率与 AUC](../algorithms/group_a048_xattnmark_audio/results/Table6.csv)
- [Table 7：不同候选池的归因](../algorithms/group_a048_xattnmark_audio/results/Table7.csv)

## 架构消融与补充评测

完整模型（`full`）、去掉时间调制（`no_temporal`）、以逐帧线性读出替换注意力消息头（`no_crossattn`）、固定 γ（`no_gamma`）及去掉 TF 损失（`no_tf`）各训练 **73,000 步**。Figure 6 的三条曲线记录验证集消息位准确率。到 73k 时，完整模型为 **99.67%**，去掉时间调制为 **97.43%**，替换注意力消息头为 **95.29%**。后者更晚脱离约 50% 的水平，这条曲线反映了整套消息头替换在本次训练中的影响。 [五组完训审计](../assets/group-a048/evidence/status.json) · [Figure 6 原始数据](../assets/group-a048/data/Figure6.csv)

![Figure 6：完整模型、去掉时间调制与替换交叉注意力消息头的验证集消息位准确率](../assets/group-a048/figures/Figure6.svg)

补充评测完成 **135/137 项**，尚缺 10,000 用户池的 `alpha_3_10000` 和 `alpha_14_10000` 两个水印强度点。 [补测状态](../assets/group-a048/evidence/supplement_status.json) · [强度曲线数据](../assets/group-a048/data/Figure10.csv)

- [课程复现报告 PDF](../assets/group-a048/report.pdf)
- [全部实验图](../assets/group-a048/figures/) · [报告数据表](../assets/group-a048/data/) · [评测与审计记录](../assets/group-a048/evidence/)
- [训练、消融与评测源码](../training_source_code/) · [复跑与版本说明](group-a048-training.md)
