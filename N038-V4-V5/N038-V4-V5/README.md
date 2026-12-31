# N038 · V4 与 V5 音频水印

本项目基于论文 [A robust audio watermarking system with SC-SGELU-DCNN and BCC algorithm for security](https://doi.org/10.1007/s11042-026-21865-8) 开展复现与改进。仓库聚焦两种音频水印方案，比较变速、压缩和低通滤波对水印恢复的影响。V4 和 V5 均为课程项目扩展。

| 版本 | 嵌入策略 | 接收端所需位置图 |
| --- | --- | ---: |
| [V4](e20/codec4.py) | 56 个时隙，配合变速后对齐与纠错 | 392 字节 |
| [V5](e20/codec5.py) | 96 个时隙，将候选频点集中到 375 至 3,812.5 Hz | 336 字节 |

两版共用 [A48 接收网络](e20/network.py) 和 [第 20 轮权重索引](e20/frozen20.json)，每个随机种子对应一份权重。目录名 `main` 表示共享网络。接收端读取带水印音频、配套的公开参数和冻结权重，无需原始音频。不同版本的位置图不能混用。

## 快速开始

从[小组仓库根目录](../../README.md)开始，先按根目录说明在仓库外安装完整 E20 权重。使用 Python 3.12 和 CPU。权重从用户目录下的 `.n038/e20` 读取，设置 `N038_MODEL_DIR` 可另行指定包含 `weights/` 的目录。以下命令进入 V4/V5 模块后运行，自检与默认对照无需训练数据或 FFmpeg。

```bash
cd N038-V4-V5/N038-V4-V5
python -m pip install -r requirements.txt
python -B e20/check.py
python -B e20/evaluate.py --out runs/demo
```

自检校验 10 份权重，按 V4 和 V5 各两个样例重新嵌入、提取，比较参考音频、公开参数与预测结果，并在内存中验证一次训练更新。成功时最后一行显示 `PASS`。

默认对照在一段演示音频上测试无扰动、1.05 倍变速与 4 kHz 低通。打开 `runs/demo/summary.csv` 查看结果。重复执行时请换用新的输出目录。

## 单独嵌入与提取

以下示例选择 V5 和种子 129。测试 V4 时将 `v5` 换为 `v4`，并使用新的输出文件名。示例应输出 `Match: True`。

```bash
python -c "from pathlib import Path; Path('runs').mkdir(exist_ok=True)"
python e20/interface20.py embed v5 129 e20/demo20/carrier.wav e20/demo20/payload_129.bin runs/marked.wav runs/public.json
python e20/interface20.py read runs/marked.wav runs/public.json runs/pred.bin
python -c "from pathlib import Path; print('Match:', Path('e20/demo20/payload_129.bin').read_bytes()==Path('runs/pred.bin').read_bytes())"
```

使用 16 kHz 单声道 PCM16 WAV，推荐每段 4 秒。每段写入 1,024 位，输入文件恰好 1,024 字节，每字节为 0 或 1。仅对变速且已补零至原长的音频，在提取命令末尾添加 `--padded`。研究用载荷映射仅用于功能实验，请勿用来保护敏感数据。

## 对照结果

下表为合成音频种子 121 的完整图像恢复数。6 条合成音频共 96 段，各版本使用相同的分段、载荷和接收权重。

| 版本 | 无扰动 | 1.05 倍变速 | 4 kHz 低通 | MP3 64 kbps |
| --- | ---: | ---: | ---: | ---: |
| V4 | 96/96 | 96/96 | 0/96 | 32/96 |
| V5 | 96/96 | 87/96 | 96/96 | 96/96 |

本次对照中，V5 在低通和 MP3 压缩下完整恢复的图像更多，V4 在变速下表现更好。表中数据仅代表这次单种子评测。[逐段记录](results/synth_seed121/segments.csv) 和 [汇总表](results/synth_seed121/summary.csv) 另含纠错前后错误位及嵌入失真。

## 更多实验

- [实验指南](docs/experiments.md) 说明如何加入 MP3 条件、批量评估本地录音和训练共享网络。MP3 条件需安装含 libmp3lame 的 FFmpeg。
- [收发接口](e20/interface20.py) 选择版本并校验权重。[配对评测](e20/evaluate.py) 使用同一载荷分别嵌入两个版本，再调用[音频扰动函数](e20/n038/attacks.py)。
- [训练脚本](e20/train20.py) 配合[数据准备脚本](e20/prepare.py) 训练共享网络。训练数据及完整外部音频包需在本地另备，仓库仅提供演示音频、[合成输入清单](docs/synthetic_manifest.json)和[真实录音来源](docs/recordings.md)。
