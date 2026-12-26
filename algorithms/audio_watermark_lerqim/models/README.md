# 模型权重说明

本项目不包含训练得到的神经网络权重。音频水印算法是确定性的信号处理流程，不存在 `.pt`、`.pth`、`.onnx`、`.ckpt` 等模型权重文件。

全部“模型参数”已写入 `model-config.json`，并在源码中作为默认值：

- 小波基：Daubechies D4
- 帧长：512 点
- DWT 层数：4
- 基线量化步长：Δ = 0.20
- LER-QIM 步长：s = 0.45
- MLNCML：16 个格点、160 步预热，参数由密钥哈希派生

完整离线包（含源码、示例音频、实验数据、图表、报告）位于 `release/audio-watermark-assignment.zip`。
