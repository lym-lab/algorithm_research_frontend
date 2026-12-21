# 唐丹霖 · 正式训练数据及环境来源

这些小型复现元数据直接来自唐丹霖发布的 A046_Handoff.zip，经压缩包校验及 CRC 检查。ZIP SHA-256 `4a62a295951254c5547a78055bd5781d469a898967c2e97a4cd2ea96c2feef88`，对应源码 `3acd44666656dcbb31a2a67f042bea5dbe8c8d29`。权重与音频不在Git中。

- [manifest.csv](manifest.csv)（原归档 data/libritts_60min/manifest.csv，SHA-256 `d2192a462bcff24681ac6e660c8b5b53d914ea446dc7c2f3f23d783d1d62b0ba`）：594 train、12 val、46 test，共652段；复核三个划分说话人互不相交，仅有公开LibriTTS ID和相对路径。恢复数据后复制到项目 data/libritts_60min/manifest.csv，clips/ 路径从manifest目录解析。语音来源见[数据来源](../libritts-attribution.md)、[官方语料恢复](../stage4/MEMBER_A_HANDOFF.md)。
- [HANDOFF.json](HANDOFF.json)：来源版本、权重校验值、训练步数及证据范围。
- [训练环境记录](training-environment.json)及[历史依赖清单](training-pip-freeze.txt)：训练当时的环境，实际整合推理环境参见[最终复现](../FINAL_REPRODUCTION.md)。
- [模型说明](../../model.md) · [训练结果](../../results/model/libritts_60min_stage2/) · [权重及下载](../../README.md#5-环境与安装)。
