# 唐丹霖 数据与评估交接

> **历史记录（第三阶段数据）**：下文数据、环境和未完成事项均对应当时的实验版本。最终状态、正式权重和现行运行方式见 [根 README](../../README.md)、[最终复现指南](../FINAL_REPRODUCTION.md) 和[最终评估](../research/stage7/STAGE7_FORMAL_EVALUATION_REPORT.md)。历史 A/B 标识分别指唐丹霖、吴涵语。

正式接口仍为 `discretewm_lite.api`。统一签名包含 `seed=42`、`position_mode="fixed"`、`checkpoint_path=None`。输入输出统一 24 kHz 单声道 PCM16，输出保持采样数。提取重新读实际 WAV，位串长度固定，未知位写 `?`，预测置信度可为空。

| 原始子集 | 用途 | 已完成的样本 |
| --- | --- | --- |
| dev-clean | 保留阶段二自定义划分。步长和投票验证仅用 val | 60 段、10 位，36/12/12 |
| test-clean | 正式外部测试 | 100 段、10 位 |
| test-other | 外部困难语音测试 | 100 段、10 位 |
| train-clean-100 | 独立训练来源 | 642 段、9 位，60.26 分钟 |

训练清单是嵌套的，10 分钟档为 100 段、10.20 分钟，30 分钟档为 299 段、30.12 分钟，1 小时档为 640 段、60.00 分钟。各档均包含 9 位说话人。训练选其中一份清单。验证可用 dev-clean/val，两个官方 test 留到冻结参数后。文件清单保留归档路径、采样点、原始与 PCM 内容校验值。实际核查四份数据集合的说话人和 PCM 内容，未发现复用。

在 `algorithms/group_a046_discretewm` 下运行。默认从官方归档有界下载。有完整本地归档时可加 `--archive 路径 --verify-full-archive`，其 MD5 必须匹配官方值。

```sh
python prepare_official_libritts.py prepare --subset test-clean --output ../../data/stage3/test-clean --exclude-manifest ../../data/libritts/manifest.csv
python prepare_official_libritts.py prepare --subset test-other --output ../../data/stage3/test-other --exclude-manifest ../../data/libritts/manifest.csv
python prepare_official_libritts.py prepare --subset train-clean-100 --output ../../data/stage3/train-clean-100 --exclude-manifest ../../data/libritts/manifest.csv --exclude-manifest ../../data/stage3/test-clean/manifest.csv --exclude-manifest ../../data/stage3/test-other/manifest.csv
python prepare_official_libritts.py audit ../../data/libritts/manifest.csv ../../data/stage3/test-clean/manifest.csv ../../data/stage3/test-other/manifest.csv ../../data/stage3/train-clean-100/manifest.csv --out ../../data/stage3/audit.json
```

小规模训练可传入 `--minutes 10` 或 `--minutes 30`。实际下载通过 HTTPS 验证每段的长度、范围及 ETag，未核对完整归档 MD5，相关记录在 `dataset.json`。如果实际配额未达到，脚本写明样本及下载状态后以退出码 1 结束。语料与大型模型权重应放在课程 GitHub 仓库之外。

```sh
python -m experiments.run --config configs/paper_protocol.json --backend discretewm_lite --checkpoint /path/to/model.pt --out lite_paper.csv
python -m experiments.summarize --out lite_summary lite_paper.csv
```

配置默认 fixed，模型实现后可改为 localized。实验入口保留真实误码，部署入口仍对嵌入输出做精确落盘校验。缺少模型时的实际退出记录见 `logs/lite_unavailable.log`。模型训练提交应附软件版本、权重 SHA-256、模型容量边界及双进程 WAV 例子。

LibriTTS 由 Heiga Zen 等整理，真人朗读源自 LibriVox，项目使用 CC BY 4.0 授权数据。裁剪、水印和失真示例是本项目的衍生音频。 [官方数据及许可](https://www.openslr.org/60/) · [语料论文](https://www.isca-archive.org/interspeech_2019/zen19_interspeech.html)
