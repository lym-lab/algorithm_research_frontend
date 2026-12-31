# 权重占位说明（T8 语音匿名化）

权重不进 Git，所以这里没有 `models/` 目录，也没有放任何权重文件。运行前按下面的层级建目录、放权重，`engine.py` 里 `MODELS = <本目录>/models` 按名字读取：

```text
algorithms/t8_speaker_anonymization/models/
├── wavlm-large-hf/            1.2 GB   microsoft/wavlm-large（HF 命名，加载时映射）
├── prematch_g_02500000.pt       64 MB   kNN-VC prematch HiFi-GAN 声码器
├── ref_feats/                  781 MB   245 位 LibriTTS 目标说话人参考特征（<下标>.pt）
├── knn_refs.json               416 KB   参考池清单
├── piper_libritts/              75 MB   Piper LibriTTS 904 音色 VITS（en_US-libritts_r-medium.onnx + .json）
├── faster-whisper-medium.en/   1.5 GB   Whisper medium.en（faster-whisper 格式）
└── conv/                       831 MB   本组自训 WavLMConv：conv_base.pt、conv_adv.pt、conv_adv_disc.pt
```

文件名和子目录名在 `engine.py` 里是硬编码的，不要改。下载来源、版本与 sha256 校验值统一记在仓库的 [docs/weights.md](../../docs/weights.md)。不要用 `git add -f` 把这里的权重提交进仓库。
