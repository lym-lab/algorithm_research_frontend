# 实验数据来源与复现材料

本目录发布 LibriTTS 的相对路径清单、来源参数和 SHA-256。录音本体按 [语料来源及许可](../../libritts-attribution.md) 获取。清单中的公开语料说话人 ID 用于复现分组，不含电脑用户路径。训练各档清单保存在本地，校验值见 `checksums.json`。

用 [成员 A 交接流程](../MEMBER_A_HANDOFF.md) 生成本地 `data/`，依原路径摆放 WAV。若要复用清单，校验后将对应 CSV 放回 `checksums.json` 标注的原路径，WavMark cohort 的相对路径依赖相邻的 test-clean 目录。随机种子、裁剪和失真参数见 [实验配置](../../../algorithms/group_a046_discretewm/configs) 及 [结果说明](../EXPERIMENT_RESULTS.md)。公开试听 WAV 的署名及许可见 [样例来源](../../audio-sources.md)。

大型逐条结果在本地 `docs/stage3/results/` 和 `docs/stage3/diagnostics/`，文件名与原 Stage 3 ZIP 一致。保留原 ZIP，核对归档 SHA-256 后按归档相对路径恢复。语料 WAV、训练清单和这些结果适用同一恢复位置。有些外部官方 WAV 在原 ZIP 后续由下载脚本生成，仍需用对应来源 JSON 的参数重取。
