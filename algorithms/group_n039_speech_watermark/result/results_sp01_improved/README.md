# results_sp01_improved：单组改进实验

这是修正 SVD 重构流程并加入水印归一化参数后的单组结果。它用于验证改进后的算法是否提高了载体 SNR，并保持较高的秘密语音恢复 NCC。

本目录的文件按以下方式组织：

```text
original/       原始 secret.wav 和 cover.wav
NoAttack/       未攻击的水印音频和恢复秘密音频
AS/             幅度缩放攻击结果
AWGN/           加性高斯白噪声攻击结果
LPF/            低通滤波攻击结果
RQ/             重新量化攻击结果
RS/             重采样攻击结果
MP3/            MP3 编码攻击结果
```

除 `MP3/` 外，每个攻击目录都包含：

- `attacked_watermarked.wav`：攻击后的水印载体音频；
- `recovered_secret.wav`：从攻击音频中提取出的秘密语音。

根目录的 `metrics.json` 保存所有攻击的 NCC/PESQ 指标，根目录的 `key.npz` 保存提取辅助信息。

汇报单组算法流程时，优先查看本目录的 `metrics.json`、`watermarked.wav` 和 `recovered_secret.wav`。
