# 唐丹霖 · DiscreteWM Lite 模型、训练与诊断

对应 AAAI 2025 [Speech Watermarking with Discrete Intermediate Representations](https://arxiv.org/abs/2412.13917)。本组独立近似实现；冻结正式源码 [3acd44666656dcbb31a2a67f042bea5dbe8c8d29](https://github.com/Wuhanyu405/algorithm_research_frontend/tree/3acd44666656dcbb31a2a67f042bea5dbe8c8d29)。唐丹霖负责神经模型、两阶段训练及机制诊断，吴涵语负责独立传统基线、研究扩展及系统集成。

## 实现与边界

| 模块 | 实现位置与状态 |
| --- | --- |
| STFT/iSTFT | [audio.py](discretewm_lite/audio.py)，24 kHz、FFT/window400、hop80；使用原相位重建实际PCM16 WAV |
| Encoder/VQ/CVQ | [网络](discretewm_lite/models/networks.py)、[量化器](discretewm_lite/models/vq.py)，128×32码本，straight-through；实现可选CVQ式EMA使用率、closest特征锚点及低使用码字更新，60分钟训练启用；无CVQ对比损失 |
| Masked Decoder、Localizer、Restorer | [网络](discretewm_lite/models/networks.py)，重建掩码帧，逐帧定位及奇偶预测 |
| Manipulator | [网络](discretewm_lite/models/networks.py)、[候选选择](discretewm_lite/selection.py)，两层四头 Transformer 预测掩码 Token；第二阶段冻结其它模块并训练目标；推理约束目标奇偶候选 |
| 第一、第二阶段训练 | [train_stage1.py](discretewm_lite/train_stage1.py)、[train_stage2.py](discretewm_lite/train_stage2.py)，[60分钟Stage1](configs/stage1_libritts_60min.yaml)、[Stage2](configs/stage2_libritts_60min.yaml) |
| 推理与测试 | [统一API](discretewm_lite/api.py)、[推理](discretewm_lite/infer.py)、[模型测试](discretewm_lite/tests/)；fixed由种子确定位置，localized使用已知位长的Top-k定位，无独立语句级检测 |

原论文全规模训练、GAN判别器、语句级Z-test及论文指标未得到复现。Stage1工程联调和早期100条训练音频的受控诊断是历史实验。正式Stage2为小规模训练权重，工程已实际接入，但水印恢复效果有限。

## 真实训练与评估（60分钟语料包）

训练594段、约54.38分钟，验证12段，独立测试46段；按说话人隔离。Stage1训练5000步，选择验证最佳第2250步；Stage2训练5000步，选择第5000步。Stage2元数据 `manipulator_trained=true`。选择基于验证BER、修改位保留及SNR；独立test不参与选择。

| 协议 | BER | 完整恢复 | 修改位保留 |
| --- | --- | --- | --- |
| Stage1 best2250，12段验证8位 | 45.83% | 0/12 | 9/49 |
| Stage2 step5000，12段验证8位 | 36.46% | 0/12 | 10/49 |
| Stage2 step5000，独立46段8位测试 | 42.39% | 0/46 | 30/184 |
| 独立冻结协议（8/32位、两位置模式） | 32位四条件fixed 49.33%、localized 49.39% | 0/360 | 见冻结明细 |

以上训练测试与独立冻结评估的语料、条件及分母有区别。码字修改经Decoder重建后的残留不足是现有诊断指向的主要问题。操纵器预测准确率不能等同于落盘音频恢复率。

- [完整训练、诊断笔记和运行命令](notes/model.md)
- [Stage1真实训练日志与曲线](results/model/libritts_60min_stage1/) · [Stage2真实训练日志、曲线和独立test](results/model/libritts_60min_stage2/) · [权重选择记录](results/model/libritts_60min_selection.json)
- [原始训练清单和环境](docs/model-data-provenance/README.md) · [数据校验、划分、基准](results/model/data60/) · [候选保留诊断](results/model/libritts_60min_candidate_retention/) · [Decoder敏感性](results/model/libritts_60min_decoder_sensitivity/) · [Manipulator保留诊断](results/model/libritts_60min_manipulator_retention/)
- [独立正式评估](docs/research/stage7/STAGE7_FORMAL_EVALUATION_REPORT.md) · [最终复现矩阵](docs/research/stage7/STAGE7_FINAL_REPRODUCTION_MATRIX.md)
- [正式权重下载、校验及加载](docs/FINAL_REPRODUCTION.md) · [训练依赖](requirements-model.txt) · [根 README](README.md)
