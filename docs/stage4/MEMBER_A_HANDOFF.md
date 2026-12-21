# A046 唐丹霖 数据与模型接入交接

> **历史记录（第四阶段数据）**：下文数据、环境和未完成事项均对应当时的实验版本。最终状态、正式权重和现行运行方式见 [根 README](../../README.md)、[最终复现指南](../FINAL_REPRODUCTION.md) 和[最终评估](../research/stage7/STAGE7_FORMAL_EVALUATION_REPORT.md)。历史 A/B 标识分别指唐丹霖、吴涵语。

输入沿用 v1.1，24 kHz 单声道 PCM16 WAV。`discretewm_lite.api.embed` 和 `extract` 的正式定义见原接口文档。第四阶段字节保留基线 `watermark/baseline.py` 与适配 `watermark/api.py`。对照入口可以接收真实权重并从实际 WAV 提取，缺失权重时终止当前模型试验并记录，不生成该模型结果。

## 精确恢复数据

三份官方冻结清单的 `archive_member` 记录确定了每个来源。恢复工具检查官方完整归档 MD5，或阶段三冻结 gzip 前缀 SHA-256，然后在 tar 流中逐个读取指定成员。分别校验原档字节、处理后完整 WAV、采样率、采样点与 PCM 帧 SHA-256。失败保留具体成员与状态，命令整体返回非零。目标已有正确文件时复用，错误文件默认保留并报错，明确修复时使用 `--replace-invalid`。

在 `algorithms/group_a046_discretewm` 中运行。Windows PowerShell 可用 `py -3.12 -m pip install -r requirements.txt`，然后把示例里的 `python` 换成 `py -3.12`。Linux 可用 Python 3.12 虚拟环境。命令不用 Bash 通配符或 GNU 解压工具。

```sh
python restore_frozen_libritts.py --subset test-clean --log restore-clean.json
python restore_frozen_libritts.py --subset test-other --log restore-other.json
python restore_frozen_libritts.py --subset train-clean-100 --tier 10 --log restore-10min.json
python restore_frozen_libritts.py --subset train-clean-100 --tier 30 --log restore-30min.json
python restore_frozen_libritts.py --subset train-clean-100 --tier 60 --log restore-60min.json
```

默认缓存官方压缩前缀且校验成功后才原子提交。可用 `--archive 路径` 读取一个已缓存的冻结前缀或官方完整归档。按档恢复可省本地 WAV 空间。训练三个档分别是 100、299、640 段，来源相同且互相包含，因此应选择一个档。默认无 `--tier` 恢复 642 段。正式 200 段 WAV 和 642 段训练成员均已精确恢复。HTTP 路径另用真实 OpenSLR 的 128 KiB 前缀验证字节传输。新官方 WAV 本体由恢复工具或组内分发提供。

独立交付 `A046_LibriTTS_train_10min.zip` 和 `A046_LibriTTS_dev_validation.zip`。前者含 9 位说话人 100 段，后者保留阶段二 dev-clean 验证集 2 位说话人 12 段。ZIP 内有归属、CC BY 4.0 入口、清单与 WAV/PCM 两种哈希。dev-clean 本体已随工程保留，验证 ZIP 便于单独交接。官方 test-clean/test-other 只用于独立评估，训练示例和调试应留在 train/dev。大数据、公开模型权重和研究权重用交付包或认可的平台传递。

## 模型验收及统一对照

以下权重路径是命令占位。请指向唐丹霖 实际的本地权重。

```sh
python -m deploy.stage4.probe_model --wav ../../public/samples/group_a046_discretewm/input.wav --checkpoint /path/to/member-a.pt --out lite-probe.json
python -m experiments.run --config configs/stage4_matched.json --backend discretewm_lite --checkpoint /path/to/member-a.pt --out lite-matched.csv
```

配置锁定 1 秒、32 位及统一失真和裁剪起点。模型若只支持其它宽度，另建显式协议并保留不支持证据。`extract` 可返回预测置信度和 `01?` 位串，问号按擦除统计。模型接口没有独立存在性检测证据时，误接收率为不可测。预先校准的检测模块可另接检测协议，原始 test 数据不应用于选择阈值。后端部署通过服务端 `A046_CHECKPOINT_PATH` 设置，浏览器不能上传权重或传入本地文件路径。

- 研究模型的三个小型 CPU 权重在第四阶段独立归档的 `docs/stage4/research`；Git 中不含权重，使用 `torch.load(weights_only=True)`。CPU 版 `torch==2.7.1` 实测。该目录的权重属于 吴涵语的原理验证，接口与 唐丹霖的正式模型分开。
- WavMark 官方权重为 M4869/WavMark 发布的 `step59000_snr39.99_pesq4.35_BERP_none0.30_mean1.81_std1.81.model.pkl`。实测 SHA-256 为 `7a3d873d115c2c644685fb4cf109bdb299718296b88c871d3cf1c8e4cbc13144`，通过 CPU 2.7.1、wavmark 0.0.3 复现。[权重来源](https://huggingface.co/M4869/WavMark)
