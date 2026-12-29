# A036 算法与实验

[本机运行步骤](../../README.md#本机运行) · [五组结果](docs/40_VG完整步数对照.md) · [报告](../../docs/A036/report.pdf) · [推理依赖](requirements.txt)

## 源码导航

网页把录音交给 [adapter.py](adapter.py)，由 [Pipeline.protect](vguard/pipeline.py) 生成保护音和两段模仿音。点击「用样例试一试」时，页面会载入原始素材，点击「开始处理」才会重新计算。

| 环节 | 实现 |
| --- | --- |
| 原论文方法 | [两阶段扰动优化](vguard/attack.py)、[可微特征提取](vguard/features.py) |
| 谱投影 | [听觉掩蔽与时频上限](vguard/masking.py)、[投影迭代](vguard/staged_recovery.py) |
| 合成反馈 | [合成音声纹损失](vguard/feedback.py)、[近似波形重建](vguard/joint_recovery.py) |
| 自适应预算 | [试合成、风险判断和候选筛选](vguard/online.py) |
| 语音转换 | [AdaIN-VC 接口](vguard/vc/adainvc.py)、[原模型实现](third_party/ada_in_vc/model.py)（[Apache 2.0](third_party/ada_in_vc/LICENSE)） |
| 评测 | [在线声纹](vguard/asv.py)、[离线 GE2E、MOSNet、Whisper](vguard/metrics/staged.py) |

## 同一句话对比不同方法

按根目录说明启动 `local.py` 后，在第二个终端激活同一个 Python 环境，进入 `algorithms/group_a036_voice_guard/`。以下命令均在这个目录运行。

```sh
python compare.py
python compare.py --example p234 --methods vg vg-fast vg-feedback vg-adaptive
```

第一行使用 p225 的短录音跑快速谱投影。第二行用 p234 的同一段录音和 p226 的同一句话依次运行四种方法。若希望加入原论文完整步数，在方法列表中加 `vg-full`。改过后端端口时加 `--port 端口号`。

每次推理在仓库根目录 `outputs/comparison/` 下单独保存。先听 `original_trimmed.wav` 和 `defended.wav`，再听 `conv_from_clean.wav` 和 `conv_from_defended.wav`。`report.json` 记录实际采用的候选、声纹相似度和耗时。各方法使用相同输入，反馈与自适应阶段可能因为初始效果已足够或候选未通过复核而跳过。

## 复算论文实验表

```sh
python local.py --review
```

[统计脚本](tools/paired_full_report.py) 读取[抽样清单](docs/evidence/2026-12-13-blind/blind.json)、[四组记录](docs/evidence/2026-12-13-blind/results.json)和[完整步数记录](docs/evidence/2026-12-13-blind/vg-full.json)，核对抽样顺序、有效样本和候选选择，重算五行指标。此步骤不生成音频。`Defended` 的分母是原本就能模仿成功的 46 组，`Reference OK` 的分母是 40 条发布录音。

## 整批推理

[四组实验流程](docs/39_新录音四组对照.md)和[完整步数补测](docs/40_VG完整步数对照.md)是原批量实验的入口。它们需要 Linux、CUDA 和额外评测资源。只用网盘推理包时，请运行上面的单句实验或复算表格。

- [数据清单](docs/evidence/2026-12-13-blind/blind.json)中的 40 条参考语音和同名文本按相对路径放在 `outputs/spectrum_trial/`，清单复制为该目录的 `blind.json`。内容句、目标录音、试合成与反馈用句放在 `data/VCTK22/<说话人>/`。
- 将推理包在本目录解压得到 `checkpoints/`、`data/` 和 `outputs/`。另需 [原实验配置](docs/evidence/2026-11-09-discriminant-blend/protocol.json) 指定的目标嵌入库、`outputs/paper_quality/ge2e-registry.npz`、`checkpoints/mosnet-original/cnn_blstm.h5` 及 Whisper `small.en`。这些单独的评测资源不在推理包内。安装 [批量评测依赖](evaluation-requirements.txt) 和 FFmpeg。
- [基线与反馈](scripts/sparse_trial.py)、[自适应阶段](scripts/adaptive_trial.py)和 [VG 两组](scripts/paired_vg.py)共用同一份清单。先执行 `python scripts/paired_vg.py --check` 验证输入，再按实验流程运行。

## 本地测试

```sh
python -m unittest discover -s tests
python tests/test_features.py
python tests/test_masking.py
```

本分支收录自[项目源码 c4caf5c](https://github.com/Abyss-sword/Voice-Guard/tree/c4caf5cd84fd05298764d5d592ebe660e8aa890d)，保留五组实验所需的子集。五段固定反馈录音的来源和许可见 [VCTK 记录](vguard/feedback_assets/reference.json)。
