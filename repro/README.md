# AlignMark 论文复现

复现目标是论文 Table I–IV，以及可用本地评测数据生成的 Fig. 1、4、5。主模型使用作者 Hugging Face 仓库的 `12f44a2d325e83cabc5832e33e3e650247fa7c4c` 和官方发布权重。作者样例执行官方嵌入和解码命令，16 个水印位均正确。

## 实验口径

- 正式评测固定从 VCTK 0.92 的 mic1、LibriSpeech test-clean 和 LJSpeech 1.1 分别抽 200 条。保留原音频时长并保存文件清单和抽样种子。LJSpeech 逐文件取自固定提交的无损镜像。LibriSpeech 下载包通过 OpenSLR 官方 MD5 核对。
- 六种方法共享同一份音频清单和失真设置。TimbreWM 使用原作者公开的原生 10 位权重和该版本的强度参数 1.0。其余方法使用 16 位。在每种比特长度下，每条样本分配一个唯一水印。原文规定 WavMark 解码失败时将预测记为全零。
- ACC 以预测正确的 bit 数除以总 bit 数计算。FAR 使用这 600 条音频各自的水印构成候选集，汉明距离并列时计为无法唯一归属。平均行对失真条件等权平均。
- 论文未公开测试清单、全部失真参数和部分重建模型的具体 checkpoint。`protocol.json` 固定了差异项，包括随机种子、滤波频率、压缩码率、重建和重采样设置。ClearerVoice 使用 FRCRN_SE_16K 并按论文加 10 dB 高斯噪声。EnCodec 使用 24 kHz 模型和 6 kbps。ViSQOL 使用 16 kHz 语音模式和 lattice 映射，NISQA 以 v2 为主，同时保留 AlignMark 的 NISQA-TTS 输出。
- 训练重用作者架构与 SpeechTokenizer 权重。公开代码的潜空间嵌入使用 `SpeechTokenizer.encode()` 的量化表示，保留发布实现。三组消融分别移除融合、VAD 损失和多尺度拼接，使用论文所述学习率和 300 epoch。从 VCTK 评测集之外的样本划出 128 条验证，采用 2 秒训练裁剪，按最低验证损失选择权重。论文未公开批量大小，三组正式训练按 GPU 实测吞吐统一设为 32。高层损失来自论文和引用的实现。VAD 能量阈值、失真采样与直通估计器是独立实现的配置。

## 服务器路径

项目路径为 `/root/autodl-tmp/alignmark-repro`。系统盘的 `/root/alignmark-env` 重用镜像的 CUDA 12.8 PyTorch 2.8，数据盘存放 `upstream/`、`datasets/`、`cache/`、`logs/` 和 `outputs/`。逐样本保留解码和指标，只缓存带水印的参考音频供听测和音质评估。

- `outputs/full/*.sqlite` 含完整数据集的预测 bit、正确 bit 数、FAR 标记、耗时及音质指标，可用同口径恢复运行。
- `outputs/tables/` 含论文格式的四张 CSV 表、带分组表头的 `Tables_I-IV.html` 和 `coverage.csv`。只有完成全部 600 样本的条件才会显示结果单元格。
- `outputs/figures/` 含由评测数据生成的客观图。图中空白栏对应尚未得出全量统计的条件。Fig. 5 选择评测清单中首条已保存全部方法输出的音频。
- Fig. 3 的 ABX 需要 20 名参与者，每人每种方法 10 个试次。`abx.py` 可生成盲测材料并按真实答卷计算置信区间。

## 参考

[论文](https://arxiv.org/html/2606.11828v1) · [AlignMark 作者仓库](https://huggingface.co/haiyunli/AlignMark/tree/12f44a2d325e83cabc5832e33e3e650247fa7c4c) · [TimbreWM 原作者权重](https://github.com/TimbreWatermarking/TimbreWatermarking/tree/main/watermarking_model#update-for-flexibility-watermark-strength-factor) · [VCTK 0.92](https://datashare.ed.ac.uk/handle/10283/3443) · [LibriSpeech](https://www.openslr.org/12/) · [LJSpeech 镜像](https://huggingface.co/datasets/flexthink/ljspeech/tree/7367bcc)
